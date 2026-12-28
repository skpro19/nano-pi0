"""Offline checks for the remote backup and local verification boundary."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / '.agents/commands/vast-train/scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import backup


class BackupTest(unittest.TestCase):
    def setUp(self):
        """Isolate the wrapper and replace AWS with a local binary stream."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.control = self.root / '.vast-train'
        self.state = self.control / 'state'
        self.state.mkdir(parents=True)
        (self.control / 'logs').mkdir()
        (self.control / 's3-env.env').touch()
        self.config = self.control / 'train-config.yaml'
        self.config.write_text(f'num_steps: 42\ncheckpoint:\n  save_dir: {self.root}/checkpoints\n'
                               f'tensorboard:\n  log_dir: {self.root}/runs\n')
        self.benchmark = self.root / 'configs/benchmark-rollouts.yaml'
        self.benchmark.parent.mkdir()
        self.benchmark.write_bytes(b'# benchmark\n' + self.config.read_bytes())
        self.enterContext(mock.patch.object(backup, 'BENCHMARK_CONFIG', self.benchmark))
        self.followup = self.root / 'configs/benchmark-followup.yaml'
        self.followup.write_bytes(b'# followup\n' + self.config.read_bytes())
        self.enterContext(mock.patch.object(backup, 'FOLLOWUP_CONFIG', self.followup))
        self.evaluation = self.root / 'configs/benchmark-evaluation.yaml'
        self.evaluation.write_bytes(b'# evaluation\n' + self.config.read_bytes())
        self.latest = self.root / 'checkpoints/run/latest.pt'
        self.latest.parent.mkdir(parents=True)
        self.events = self.root / 'runs/run/events.tfevents'
        self.events.parent.mkdir(parents=True)
        self.events.touch()
        self.proof = self.state / 'backup-final-proof'
        self._script(name='aws', body='''
case "$3" in
  */latest.pt) cat "$ROOT/checkpoints/run/latest.pt"; exit "${DOWNLOAD_RC:-0}" ;;
  */train-config.yaml) cat "$ROOT/.vast-train/train-config.yaml" ;;
  s3://*/runs/run/tensorboard/baseline.json) cat "$ROOT/runs/run/baseline.json" ;;
  *) echo upload >> "$ROOT/history"; exit 7 ;;
esac
''')
        self.enterContext(mock.patch.dict(os.environ, ROOT=str(self.root),
                                          PATH=f'{self.root}:/usr/bin:/bin', DOWNLOAD_RC='0',
                                          RESOLVED_CONFIG=''))

    def _script(self, *, name, body):
        """Place an executable ahead of real commands on the test PATH."""
        script = self.root / name
        script.write_text('#!/bin/bash\n' + body)
        script.chmod(0o700)

    def test_runner_selects_benchmark_by_bytes_only(self):
        """Exercise the renamed config and a comment-only near match."""
        runner = (SCRIPTS / 'runner.sh').read_text().replace('/workspace/nano-pi0', str(self.root))
        runner = runner.replace('/root/.local/bin/uv', 'uv').replace('sleep 2', 'sleep 0.05')
        self._script(name='uv', body='''
while [ ! -f "$ROOT/.vast-train/state/run-status" ]; do sleep 0.01; done
printf '%s\\n' "$@" > "$ROOT/args"
''')
        for entrypoint, source in [('train', self.config), ('benchmark_rollouts', self.benchmark),
                                   ('benchmark_followup', self.followup),
                                   ('benchmark_evaluation', self.evaluation)]:
            self.config.write_bytes(source.read_bytes())
            result = subprocess.run(['bash', '-c', runner], capture_output=True, text=True,
                                    env={**os.environ, 'TRAIN_CONFIG': str(self.config)}, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((self.root / 'args').read_text().splitlines(),
                             ['run', '--locked', 'python', f'scripts/{entrypoint}.py',
                              '--config', str(self.config)])
            (self.state / 'completed').unlink()
            (self.state / 'run-status').unlink()

    def test_followup_requires_result(self):
        """No final proof or teardown authorization without the comparison artifact."""
        self.config.write_bytes(self.followup.read_bytes())
        self.latest.write_bytes(b'checkpoint')
        with mock.patch.object(backup, '_s3_digest', side_effect=[backup.digest(self.config),
                                                                 backup.digest(self.latest), 'bad']):
            result = backup.verify(run_name='run', expected_step=42, proof=self._proof())
        self.assertIn('mismatch for tensorboard/followup.json', result['checkpoints'])

    def test_benchmark_final_backup(self):
        """Require a final baseline copy, but allow periodic sync before it exists."""
        self.config.write_bytes(self.benchmark.read_bytes())
        self.latest.write_bytes(b'checkpoint')
        baseline = self.events.parent / 'baseline.json'
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 42}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws') as aws:
            backup.sync(config_path=self.config, run_name='run')
            aws.reset_mock()
            with self.assertRaises(FileNotFoundError):
                backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            self.assertFalse(self.proof.exists())
            aws.assert_not_called()
            baseline.write_bytes(b'{"results": []}\n')
            aws.side_effect = subprocess.CalledProcessError(1, 'aws')
            with self.assertRaises(subprocess.CalledProcessError):
                backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            self.assertFalse(self.proof.exists())
            aws.side_effect = None
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            aws.assert_any_call('s3', 'cp', str(baseline),
                                f's3://{backup._bucket()}/runs/run/tensorboard/baseline.json',
                                '--only-show-errors')
        self.assertEqual(json.loads(self.proof.read_text()),
                         dict(self._proof(), baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest()))

    def test_watcher_requires_benchmark_proof_and_s3_bytes(self):
        """A missing hash, substituted config or corrupt object must stop verification."""
        self.config.write_bytes(self.benchmark.read_bytes())
        self.latest.write_bytes(b'checkpoint')
        baseline = self.events.parent / 'baseline.json'
        baseline.write_bytes(b'{}')
        proof = dict(self._proof(), baseline_sha256=hashlib.sha256(b'{}').hexdigest())
        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(self.benchmark), CONFIG_SLUG='000-benchmark-rollouts'), \
                mock.patch.object(backup, '_aws', return_value=mock.Mock(returncode=1)) as events:
            result = backup.verify(run_name='run', expected_step=42, proof=self._proof())
            self.assertIn('mismatch for tensorboard/baseline.json', result['checkpoints'])
            baseline.write_bytes(b'[]')
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertIn('mismatch for tensorboard/baseline.json', result['checkpoints'])
            self.config.write_bytes(b'# other\n' + self.benchmark.read_bytes())
            result = backup.verify(run_name='run', expected_step=42, proof=self._proof())
            self.assertIn('does not match local config', result['checkpoints'])
            events.assert_not_called()
            self.config.write_bytes(self.benchmark.read_bytes())
            baseline.write_bytes(b'{}')
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertIn('verified', result['checkpoints'])
            self.assertIn('baseline.json', result['checkpoints'])
            self.assertIn('failed', result['tensorboard'])
            events.assert_called_once()

    def test_delayed_checkpoint_then_retry_exhaustion(self):
        """Real discovery polls must not spend any of the three upload attempts."""
        self._script(name='sleep', body='''
echo "sleep $1" >> "$ROOT/history"
if [ "$1" = 5 ] && [ "$(wc -l < "$ROOT/history")" = 4 ]; then
  echo saved > "$ROOT/checkpoints/run/latest.pt"
fi
''')
        wrapper = (SCRIPTS / 'ckpt-bkp-wrapper.sh').read_text()
        wrapper = wrapper.replace('/workspace/nano-pi0/.agents/commands/vast-train/scripts', str(SCRIPTS))
        wrapper = wrapper.replace('/workspace/nano-pi0', str(self.root))
        wrapper = wrapper.replace('/root/.local/bin/uv run --locked python', sys.executable)
        result = subprocess.run(['bash', '-c', wrapper], capture_output=True, text=True,
                                env={**os.environ, 'CONFIG_PATH': str(self.config)}, timeout=15)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual((self.root / 'history').read_text().splitlines(),
                         ['sleep 5'] * 4 + ['upload', 'sleep 30', 'upload', 'sleep 60', 'upload'])
        failure = json.loads((self.state / 'backup-failed').read_text())
        self.assertEqual(failure['attempts'], 3)
        self.assertEqual(failure['exit_code'], 1)
        self.assertEqual((self.state / 'run-name').read_text().strip(), 'run')
        self.assertFalse((self.state / 'backup-final-succeeded').exists())
        self.assertFalse((self.state / 'backup-last-succeeded').exists())

    def test_final_proof_requires_matching_training_state_and_upload(self):
        """A stale step, foreign checkpoint or failed upload cannot publish proof."""
        self.latest.write_bytes(b'local checkpoint')
        torch = mock.Mock()
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws') as aws:
            for run, step in [('other', 42), ('run', 41), ('run', 42.0)]:
                torch.load.return_value = {'run_id': run, 'global_step': step}
                with self.assertRaises(RuntimeError):
                    backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
                self.assertFalse(self.proof.exists())
            aws.assert_not_called()
            torch.load.return_value = {'run_id': 'run', 'global_step': 42}
            aws.side_effect = [None, None, None, subprocess.CalledProcessError(1, 'aws')]
            with self.assertRaises(subprocess.CalledProcessError):
                backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            self.assertFalse(self.proof.exists())
            aws.side_effect = None
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            torch.load.assert_called_with(self.latest, map_location='cpu', weights_only=True, mmap=True)
            self.assertEqual(aws.call_args_list[0].args[:3], ('s3', 'cp', str(self.latest)))
        self.assertEqual(json.loads(self.proof.read_text()), self._proof())

    def _proof(self):
        """Return the trusted reference before mutating the fake S3 objects."""
        return {'run_name': 'run', 'global_step': 42,
                'sha256': hashlib.sha256(self.latest.read_bytes()).hexdigest(),
                'config_sha256': hashlib.sha256(self.config.read_bytes()).hexdigest()}

    def test_local_verification(self):
        """Reject a stale proof, corrupted stream or nonzero AWS exit after EOF."""
        self.latest.write_bytes(bytes(range(256)) * 4096)
        proof = self._proof()
        with mock.patch.object(backup, '_aws', return_value=mock.Mock(returncode=1)) as events:
            for invalid in [dict(proof, global_step=41), dict(proof, run_name='other'), {}]:
                result = backup.verify(run_name='run', expected_step=42, proof=invalid)
                self.assertTrue(result['checkpoints'].startswith('failed'))
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertTrue(result['checkpoints'].startswith('verified'), result)
            self.assertTrue(result['tensorboard'].startswith('failed'))
            with mock.patch.dict(os.environ, DOWNLOAD_RC='7'):
                result = backup.verify(run_name='run', expected_step=42, proof=proof)
                self.assertIn('could not download', result['checkpoints'])
            self.latest.write_bytes(b'x' * self.latest.stat().st_size)
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertIn('mismatch for latest.pt', result['checkpoints'])
            self.config.write_text('other')
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertIn('mismatch for train-config.yaml', result['checkpoints'])
            events.assert_called_once()
