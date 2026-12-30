"""Offline checks for bounded concurrent S3 snapshot verification."""

import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / '.agents/commands/vast-train/scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import backup


class DigestSpy:
    """Thread-safe fake _s3_digest that records concurrency and object URIs."""

    def __init__(self, *, digests, delay=0.0, error_uri=None):
        self.digests = digests
        self.delay = delay
        self.error_uri = error_uri
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls = []

    def __call__(self, uri):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append(uri)
        try:
            if self.delay:
                time.sleep(self.delay)
            if uri == self.error_uri:
                raise RuntimeError(f"could not download {uri}")
            if uri not in self.digests:
                raise AssertionError(f"unexpected object {uri}")
            return self.digests[uri]
        finally:
            with self.lock:
                self.active -= 1


class SnapshotVerificationTest(unittest.TestCase):
    def setUp(self):
        """Isolate S3 names, benchmark paths and temp config from the workspace."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bucket = 'snapshot-test-bucket'
        self.config = self.root / 'train-config.yaml'
        self.config.write_text(
            f'num_steps: 42\ncheckpoint:\n  save_dir: {self.root}/checkpoints\n'
            'tensorboard:\n  enabled: false\n'
        )
        self.enterContext(mock.patch.dict(os.environ, {
            'S3_BUCKET': self.bucket,
            'RESOLVED_CONFIG': '',
            'CONFIG_SLUG': '',
        }))
        self.enterContext(mock.patch.object(
            backup, 'BENCHMARK_CONFIG', self.root / 'missing-benchmark.yaml'))
        self.enterContext(mock.patch.object(
            backup, 'FOLLOWUP_CONFIG', self.root / 'missing-followup.yaml'))

    def _snapshots(self, *, count):
        """Return valid snapshot entries with distinct filenames and digests."""
        return [
            {
                'filename': f'step_{index:08d}.pt',
                'sha256': hashlib.sha256(f'snapshot {index}'.encode()).hexdigest(),
            }
            for index in range(1, count + 1)
        ]

    def _verify_proof(self, *, snapshots):
        """Build a minimal training proof accepted by verify()."""
        return {
            'run_name': 'run',
            'global_step': 42,
            'sha256': hashlib.sha256(b'latest').hexdigest(),
            'config_sha256': hashlib.sha256(b'config').hexdigest(),
            'snapshots': snapshots,
        }

    def _training_context(self, *, snapshots):
        """Return config proof inputs and expected S3 digests for snapshot verification."""
        proof = {
            'run_name': 'run',
            'global_step': 42,
            'sha256': hashlib.sha256(b'latest').hexdigest(),
            'config_sha256': hashlib.sha256(b'config').hexdigest(),
            'snapshots': snapshots,
        }
        config_uri = f's3://{self.bucket}/{backup.RUNS_BASE}/run/train-config.yaml'
        latest_uri = f's3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/latest.pt'
        digests = {
            config_uri: proof['config_sha256'],
            latest_uri: proof['sha256'],
        }
        for snapshot in snapshots:
            if isinstance(snapshot, dict) and isinstance(snapshot.get('filename'), str):
                uri = f"s3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/{snapshot['filename']}"
                digests[uri] = snapshot.get('sha256')
        return proof, digests, config_uri, latest_uri

    def _verify_context(self, *, snapshots):
        """Return proof and expected S3 digests for verify()."""
        proof = self._verify_proof(snapshots=snapshots)
        config_uri = f's3://{self.bucket}/{backup.RUNS_BASE}/run/train-config.yaml'
        latest_uri = f's3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/latest.pt'
        digests = {
            config_uri: proof['config_sha256'],
            latest_uri: proof['sha256'],
        }
        for snapshot in snapshots:
            if isinstance(snapshot, dict) and isinstance(snapshot.get('filename'), str):
                uri = f"s3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/{snapshot['filename']}"
                digests[uri] = snapshot.get('sha256')
        return proof, digests, config_uri, latest_uri

    def _invalid_snapshot_variants(self, snapshots):
        """Return malformed mutations that must be rejected before downloading anything."""
        return (
            ('not a mapping', ['bad']),
            ('missing filename', [{**snapshots[-1], 'filename': None}]),
            ('path traversal', [{**snapshots[-1], 'filename': '../step_00000009.pt'}]),
            ('wrong prefix', [{**snapshots[-1], 'filename': 'latest.pt'}]),
            ('wrong suffix', [{**snapshots[-1], 'filename': 'step_00000009.txt'}]),
            ('duplicate filename', [snapshots[0]]),
            ('short sha', [{**snapshots[-1], 'sha256': 'a' * 63}]),
            ('non-string sha', [{**snapshots[-1], 'sha256': 0}]),
        )

    def test_verify_training_snapshots_parallelizes_large_snapshot_sets(self):
        """More than eight snapshots use at most four concurrent _s3_digest calls."""
        snapshots = self._snapshots(count=9)
        proof, digests, config_uri, latest_uri = self._training_context(snapshots=snapshots)
        spy = DigestSpy(digests=digests, delay=0.03)
        with mock.patch.object(backup, 'sync') as sync, \
                mock.patch.object(backup, '_final_proof', return_value=proof), \
                mock.patch.object(backup, '_aws') as aws, \
                mock.patch.object(backup, '_s3_digest', side_effect=spy):
            result = backup.verify_training_snapshots(
                config_path=self.config, run_name='run')
        self.assertIs(result, proof)
        sync.assert_called_once_with(config_path=self.config, run_name='run')
        aws.assert_called_once_with(
            's3', 'cp', str(self.root / 'checkpoints/run/latest.pt'),
            f's3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/latest.pt',
            '--only-show-errors')
        self.assertEqual(len(spy.calls), len(digests))
        self.assertEqual(set(spy.calls), set(digests))
        self.assertEqual(spy.calls[:2], [config_uri, latest_uri])
        self.assertLessEqual(spy.max_active, 4)
        self.assertGreater(spy.max_active, 1)

    def test_verify_training_snapshots_keeps_small_sets_sequential(self):
        """Eight snapshots remain in the original sequential download order."""
        snapshots = self._snapshots(count=8)
        proof, digests, config_uri, latest_uri = self._training_context(snapshots=snapshots)
        spy = DigestSpy(digests=digests, delay=0.005)
        with mock.patch.object(backup, 'sync'), \
                mock.patch.object(backup, '_final_proof', return_value=proof), \
                mock.patch.object(backup, '_aws'), \
                mock.patch.object(backup, '_s3_digest', side_effect=spy):
            result = backup.verify_training_snapshots(
                config_path=self.config, run_name='run')
        self.assertIs(result, proof)
        expected_order = [config_uri, latest_uri] + [
            f"s3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/{snapshot['filename']}"
            for snapshot in snapshots
        ]
        self.assertEqual(spy.calls, expected_order)
        self.assertEqual(spy.max_active, 1)

    def test_verify_training_snapshots_preserves_mismatch_and_download_errors(self):
        """Parallel verification keeps the original mismatch and download messages."""
        snapshots = self._snapshots(count=9)
        proof, digests, _, _ = self._training_context(snapshots=snapshots)
        bad_snapshot = snapshots[5]
        bad_uri = f"s3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/{bad_snapshot['filename']}"
        mismatch_digests = dict(digests, **{bad_uri: '0' * 64})
        with mock.patch.object(backup, 'sync'), \
                mock.patch.object(backup, '_final_proof', return_value=proof), \
                mock.patch.object(backup, '_aws'), \
                mock.patch.object(
                    backup, '_s3_digest',
                    side_effect=DigestSpy(digests=mismatch_digests)):
            with self.assertRaises(RuntimeError) as raised:
                backup.verify_training_snapshots(
                    config_path=self.config, run_name='run')
        self.assertEqual(str(raised.exception), f'SHA-256 mismatch for {bad_uri}')
        with mock.patch.object(backup, 'sync'), \
                mock.patch.object(backup, '_final_proof', return_value=proof), \
                mock.patch.object(backup, '_aws'), \
                mock.patch.object(
                    backup, '_s3_digest',
                    side_effect=DigestSpy(digests=digests, error_uri=bad_uri)):
            with self.assertRaises(RuntimeError) as raised:
                backup.verify_training_snapshots(
                    config_path=self.config, run_name='run')
        self.assertEqual(str(raised.exception), f'could not download {bad_uri}')

    def test_verify_training_snapshots_validates_all_names_before_download(self):
        """Malformed late snapshot entries abort before any upload copy or digest read."""
        base = self._snapshots(count=8)
        for label, replacement in self._invalid_snapshot_variants([*base, self._snapshots(count=9)[-1]]):
            with self.subTest(label=label):
                snapshots = [*base, replacement[0]]
                proof, digests, _, _ = self._training_context(snapshots=snapshots)
                spy = DigestSpy(digests=digests)
                with mock.patch.object(backup, 'sync'), \
                        mock.patch.object(backup, '_final_proof', return_value=proof), \
                        mock.patch.object(backup, '_aws') as aws, \
                        mock.patch.object(backup, '_s3_digest', side_effect=spy):
                    with self.assertRaises(RuntimeError) as raised:
                        backup.verify_training_snapshots(
                            config_path=self.config, run_name='run')
                self.assertEqual(str(raised.exception), 'malformed snapshot verification')
                self.assertEqual(spy.calls, [])
                aws.assert_not_called()

    def test_verify_parallelizes_large_snapshot_sets(self):
        """verify() reads more than eight snapshot objects with at most four workers."""
        snapshots = self._snapshots(count=9)
        proof, digests, config_uri, latest_uri = self._verify_context(snapshots=snapshots)
        spy = DigestSpy(digests=digests, delay=0.03)
        tensorboard_copy = mock.Mock(returncode=1)
        with mock.patch.object(backup, '_s3_digest', side_effect=spy), \
                mock.patch.object(backup, '_aws', return_value=tensorboard_copy):
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
        self.assertTrue(result['checkpoints'].startswith(
            'verified latest.pt step 42 and train-config.yaml SHA-256'))
        self.assertIn('9 periodic snapshot SHA-256', result['checkpoints'])
        self.assertEqual(len(spy.calls), len(digests))
        self.assertEqual(set(spy.calls), set(digests))
        self.assertEqual(spy.calls[:2], [config_uri, latest_uri])
        self.assertLessEqual(spy.max_active, 4)
        self.assertGreater(spy.max_active, 1)

    def test_verify_keeps_small_snapshot_sets_sequential(self):
        """verify() keeps the original sequential order for eight snapshots."""
        snapshots = self._snapshots(count=8)
        proof, digests, config_uri, latest_uri = self._verify_context(snapshots=snapshots)
        spy = DigestSpy(digests=digests, delay=0.005)
        with mock.patch.object(backup, '_s3_digest', side_effect=spy), \
                mock.patch.object(backup, '_aws', return_value=mock.Mock(returncode=1)):
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
        self.assertTrue(result['checkpoints'].startswith('verified'))
        expected_order = [config_uri, latest_uri] + [
            f"s3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/{snapshot['filename']}"
            for snapshot in snapshots
        ]
        self.assertEqual(spy.calls, expected_order)
        self.assertEqual(spy.max_active, 1)

    def test_verify_preserves_snapshot_mismatch_and_download_errors(self):
        """Parallel verify() keeps exact mismatch and download error strings."""
        snapshots = self._snapshots(count=9)
        proof, digests, _, _ = self._verify_context(snapshots=snapshots)
        bad_snapshot = snapshots[5]
        bad_uri = f"s3://{self.bucket}/{backup.CHECKPOINT_BASE}/run/{bad_snapshot['filename']}"
        mismatch_digests = dict(digests, **{bad_uri: '0' * 64})
        with mock.patch.object(
                backup, '_s3_digest',
                side_effect=DigestSpy(digests=mismatch_digests)), \
                mock.patch.object(backup, '_aws', return_value=mock.Mock(returncode=1)):
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
        self.assertEqual(
            result['checkpoints'],
            f"failed: SHA-256 mismatch for snapshot {bad_snapshot['filename']}")
        with mock.patch.object(
                backup, '_s3_digest',
                side_effect=DigestSpy(digests=digests, error_uri=bad_uri)), \
                mock.patch.object(backup, '_aws', return_value=mock.Mock(returncode=1)):
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
        self.assertEqual(result['checkpoints'], f'failed: could not download {bad_uri}')

    def test_verify_validates_all_names_before_any_download(self):
        """A malformed later snapshot blocks all digest reads, including base objects."""
        base = self._snapshots(count=8)
        valid_last = self._snapshots(count=9)[-1]
        for label, replacement in self._invalid_snapshot_variants([*base, valid_last]):
            with self.subTest(label=label):
                snapshots = [*base, replacement[0]]
                proof, digests, _, _ = self._verify_context(snapshots=snapshots)
                spy = DigestSpy(digests=digests)
                with mock.patch.object(backup, '_s3_digest', side_effect=spy), \
                        mock.patch.object(backup, '_aws') as aws:
                    result = backup.verify(run_name='run', expected_step=42, proof=proof)
                self.assertEqual(
                    result['checkpoints'], 'failed: malformed snapshot verification')
                self.assertEqual(spy.calls, [])
                aws.assert_not_called()

        spy = DigestSpy(digests={})
        with mock.patch.object(backup, '_s3_digest', side_effect=spy), \
                mock.patch.object(backup, '_aws') as aws:
            result = backup.verify(
                run_name='run', expected_step=42,
                proof={**self._verify_proof(snapshots=[]), 'snapshots': None})
        self.assertEqual(
            result['checkpoints'], 'failed: final proof is missing snapshot verifications')
        self.assertEqual(spy.calls, [])
        aws.assert_not_called()


if __name__ == '__main__':
    unittest.main()
