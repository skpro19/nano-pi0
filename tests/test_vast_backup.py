"""Offline checks for the remote backup and local verification boundary."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml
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
                               f'tensorboard:\n  enabled: true\n  log_dir: {self.root}/runs\n'
                               'wandb:\n  enabled: false\n')
        self.benchmark = self.root / 'configs/benchmark-rollouts.yaml'
        self.benchmark.parent.mkdir()
        self.benchmark.write_bytes(b'# benchmark\n' + self.config.read_bytes())
        self.enterContext(mock.patch.object(backup, 'BENCHMARK_CONFIG', self.benchmark))
        self.followup = self.root / 'configs/benchmark-followup.yaml'
        self.followup.write_bytes(b'# followup\n' + self.config.read_bytes())
        self.enterContext(mock.patch.object(backup, 'FOLLOWUP_CONFIG', self.followup))
        self.evaluation = self.root / 'configs/benchmark-evaluation.yaml'
        self.evaluation.write_bytes(b'# evaluation\n' + self.config.read_bytes())
        self.dataloader = self.root / 'configs/benchmark-dataloader.yaml'
        self.dataloader.write_bytes(b'# dataloader\n' + self.config.read_bytes())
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
  s3://*/runs/run/wandb/run-run.wandb) cat "$ROOT/uploaded.wandb" ;;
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
                                   ('benchmark_evaluation', self.evaluation),
                                   ('benchmark_dataloader', self.dataloader)]:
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

    def test_final_wandb_transaction_only(self):
        """Periodic backups skip W&B; final backups require one exact SDK file."""
        self.enterContext(mock.patch.object(backup, 'REPO', self.root))
        self.config.write_text(self.config.read_text().replace('enabled: false', 'enabled: true'))
        self.latest.write_bytes(b'checkpoint')
        root = self.root / 'outputs/wandb'
        online = root / 'run-20260101_123456-run'
        online.mkdir(parents=True)
        (online / 'debug.log').touch()
        (online / 'run-other.wandb').touch()
        other = root / 'run-20260101_123456-other-run'
        other.mkdir()
        (other / 'run-run.wandb').touch()
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 42}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws') as aws:
            backup.sync(config_path=self.config, run_name='run')
            self.assertNotIn('wandb', str(aws.call_args_list))
            with self.assertRaisesRegex(RuntimeError, 'found 0'):
                backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            self.assertFalse(self.proof.exists())
            for directory in (online, root / f'offline-{online.name}'):
                directory.mkdir(exist_ok=True)
                transaction = directory / 'run-run.wandb'
                transaction.write_bytes(b'transactions')
                aws.reset_mock()
                backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
                uploads = [call for call in aws.call_args_list if 'wandb' in str(call)]
                self.assertEqual(uploads, [mock.call(
                    's3', 'cp', str(transaction), f's3://{backup._bucket()}/runs/run/wandb/run-run.wandb',
                    '--only-show-errors')])
                self.assertEqual(json.loads(self.proof.read_text()),
                                 dict(self._proof(), wandb_sha256=backup.digest(transaction)))
                transaction.unlink()

    def test_watcher_requires_wandb_hash_and_s3_bytes(self):
        """The trusted snapshot requires W&B verification even without TensorBoard."""
        self.config.write_text(self.config.read_text().replace('enabled: true', 'enabled: false')
                               .replace('wandb:\n  enabled: false', 'wandb:\n  enabled: true'))
        self.latest.write_bytes(b'checkpoint')
        uploaded = self.root / 'uploaded.wandb'
        uploaded.write_bytes(b'transactions')
        proof = dict(self._proof(), wandb_sha256=backup.digest(uploaded))
        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(self.config)):
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertTrue(result['checkpoints'].startswith('verified'), result)
            result = backup.verify(run_name='run', expected_step=42, proof=self._proof())
            self.assertIn('mismatch for wandb/run-run.wandb', result['checkpoints'])
            uploaded.write_bytes(b'corrupt')
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertIn('mismatch for wandb/run-run.wandb', result['checkpoints'])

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

    def _suite_fixture(self):
        """Create one complete suite artifact root for backup proof checks."""
        project = self.root / 'suite-project'
        output = project / 'outputs/dataloader/run'
        cases_dir = output / 'cases'
        cases_dir.mkdir(parents=True)
        config = self.control / 'suite-config.yaml'
        raw = {
            'kind': 'dataloader',
            'workload': 'configs/benchmark-rollouts.yaml',
            'workload_sha256': '0' * 64,
            'schedule_seed': 2026,
            'steps_per_case': 2,
            'worker_counts': [0, 2],
            'pin_memory_options': [True],
            'persistent_worker_options': [False, True],
            'output_dir': 'outputs/dataloader',
            'tensorboard_log_dir': 'outputs/tensorboard',
        }
        config.write_text(yaml.safe_dump(raw))
        from nano_pi0.benchmarking import dataloader
        case_ids = [
            case['id'] for case in dataloader.scheduled_cases(
                worker_counts=raw['worker_counts'],
                pin_memory_options=raw['pin_memory_options'],
                persistent_worker_options=raw['persistent_worker_options'],
                schedule_seed=raw['schedule_seed'],
                seed=0,
            )
        ]
        config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
        (output / 'protocol.json').write_text(json.dumps({
            'run_name': 'run',
            'config_sha256': config_sha,
            'steps_per_case': 2,
        }))
        records = [
            {
                'id': case_id,
                'status': 'complete',
                'triple': {'num_workers': 0, 'pin_memory': True, 'persistent_workers': False},
                'total_wall_s': 10.0 + index,
                'training_only_s': 8.0 + index,
                'samples_per_s': 100.0 + index,
                'validation_s': 1.0,
                'checkpoint_s': 0.5,
                'rollout_s': 0.5,
                'rollout_simulator_steps': 100,
                'peak_host_memory_mib': 2048.0,
                'epochs_crossed': 1,
            }
            for index, case_id in enumerate(case_ids)
        ]
        (output / 'cases.jsonl').write_text(''.join(
            json.dumps(record) + '\n' for record in records
        ))
        (output / 'analysis.json').write_text(json.dumps(dataloader.analyze_records(
            records=records,
            expected_cases=len(case_ids),
            run_name='run',
        )))
        (output / 'report.html').write_text('<html></html>\n')
        entries = []
        for name in ('protocol.json', 'cases.jsonl', 'analysis.json', 'report.html'):
            checksum = hashlib.sha256((output / name).read_bytes()).hexdigest()
            entries.append(f'{checksum}  {name}')
        (output / 'SHA256SUMS').write_text('\n'.join(entries) + '\n')
        proof = self.state / 'suite-proof'
        return project, output, config, proof

    def test_dataloader_sync_and_verify_require_complete_suite_evidence(self):
        project, output, config, proof = self._suite_fixture()
        with mock.patch.object(backup, 'REPO', project), \
                mock.patch.object(backup, '_aws') as aws:
            backup.sync(config_path=config, run_name='run', final_proof=proof)
            self.assertTrue(proof.is_file())
            self.assertEqual(json.loads(proof.read_text())['mode'], 'dataloader')
            aws.assert_any_call(
                's3', 'cp', str(config),
                f's3://{backup._bucket()}/runs/run/dataloader-config.yaml',
                '--only-show-errors',
            )
        data = json.loads(proof.read_text())
        files = {
            'dataloader-config.yaml': config.read_bytes(),
            'dataloader/protocol.json': (output / 'protocol.json').read_bytes(),
            'dataloader/cases.jsonl': (output / 'cases.jsonl').read_bytes(),
            'dataloader/analysis.json': (output / 'analysis.json').read_bytes(),
            'dataloader/report.html': (output / 'report.html').read_bytes(),
            'dataloader/SHA256SUMS': (output / 'SHA256SUMS').read_bytes(),
        }
        def bytes_for(uri):
            for suffix, payload in files.items():
                if uri.endswith(suffix):
                    return payload
            raise RuntimeError(f'unexpected object {uri}')
        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(config)), \
                mock.patch.object(backup, '_s3_bytes', side_effect=bytes_for):
            result = backup.verify(run_name='run', expected_step=2, proof=data)
        self.assertTrue(result['checkpoints'].startswith('verified'), result)
        self.assertTrue(result['dataloader'].startswith('verified'), result)
        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(config)), \
                mock.patch.object(backup, '_s3_bytes', side_effect=bytes_for):
            bad = dict(data, case_ids=['wrong'])
            result = backup.verify(run_name='run', expected_step=2, proof=bad)
        self.assertIn('failed', result['checkpoints'])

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
                'config_sha256': hashlib.sha256(self.config.read_bytes()).hexdigest(),
                'snapshots': []}

    def test_final_proof_binds_periodic_snapshots_and_verify_checks_them(self):
        """Every step_XXXXXXXX.pt snapshot is hashed in the proof and verified in S3."""
        self.latest.write_bytes(b"local checkpoint")
        snapshot = self.latest.parent / "step_00000001.pt"
        snapshot.write_bytes(b"periodic snapshot")
        torch = mock.Mock()
        torch.load.return_value = {"run_id": "run", "global_step": 42}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, "_aws"):
            backup.sync(config_path=self.config, run_name="run", final_proof=self.proof)
        proof = json.loads(self.proof.read_text())
        self.assertEqual(
            proof["snapshots"],
            [{"filename": snapshot.name, "sha256": backup.digest(snapshot)}],
        )
        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(self.config)), \
                mock.patch.object(
                    backup,
                    "_s3_digest",
                    side_effect=[
                        backup.digest(self.config),
                        backup.digest(self.latest),
                        "bad",
                    ],
                ):
            result = backup.verify(run_name="run", expected_step=42, proof=proof)
        self.assertIn("mismatch for snapshot step_00000001.pt", result["checkpoints"])
        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(self.config)), \
                mock.patch.object(
                    backup,
                    "_s3_digest",
                    side_effect=[
                        backup.digest(self.config),
                        backup.digest(self.latest),
                        backup.digest(snapshot),
                    ],
                ), mock.patch.object(backup, "_aws", return_value=mock.Mock(returncode=1)):
            result = backup.verify(run_name="run", expected_step=42, proof=proof)
        self.assertIn("1 periodic snapshot SHA-256", result["checkpoints"])

    def test_disabled_tensorboard_training(self):
        """Require a unique checkpoint run, final proof and both hashes, but no logs."""
        self.config.write_text(self.config.read_text().replace('enabled: true', 'enabled: false'))
        self.events.unlink()
        self.events.parent.rmdir()
        with self.assertRaisesRegex(RuntimeError, 'not ready'):
            backup.discover(config_path=self.config)
        self.latest.write_bytes(b'checkpoint')
        self.assertEqual(backup.discover(config_path=self.config), 'run')
        other = self.latest.parent.parent / 'other'
        other.mkdir()
        (other / 'latest.pt').touch()
        with self.assertRaisesRegex(RuntimeError, 'found 2'):
            backup.discover(config_path=self.config)

        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 42}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws') as aws:
            backup.sync(config_path=self.config, run_name='run')
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            self.assertNotIn('tensorboard/', str(aws.call_args_list))
            self.assertEqual([call.args[2] for call in aws.call_args_list], [
                str(self.latest.parent), str(self.config), str(self.latest),
                str(self.latest.parent), str(self.config)])
        proof = json.loads(self.proof.read_text())
        self.assertEqual(proof, self._proof())
        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(self.config)), \
                mock.patch.object(backup, '_aws') as events:
            result = backup.verify(run_name='run', expected_step=42, proof=proof)
            self.assertEqual(result['tensorboard'], backup.TB_DISABLED)
            self.assertEqual(backup.main(argv=['verify', '--run-name', 'run', '--proof',
                                                json.dumps(proof), '--expected-step', '42']), 0)
            for key in ('sha256', 'config_sha256'):
                result = backup.verify(run_name='run', expected_step=42, proof={**proof, key: 'bad'})
                self.assertTrue(result['checkpoints'].startswith('failed'), result)
            events.assert_not_called()

    def test_disabled_validation_needs_no_validation_metrics(self):
        """Offline validation disabled: training loss alone verifies TensorBoard."""
        self.config.write_text(
            self.config.read_text() + "validation:\n  enabled: false\n")
        self.latest.write_bytes(b"checkpoint")
        self.events.unlink()
        from tensorboard.compat.proto import event_pb2, summary_pb2
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        writer = EventFileWriter(str(self.events.parent))
        writer.add_event(event_pb2.Event(
            wall_time=1,
            step=1,
            summary=summary_pb2.Summary(value=[
                summary_pb2.Summary.Value(tag="train/loss", simple_value=1.0)
            ]),
        ))
        writer.flush()
        writer.close()
        event_file = next(self.events.parent.glob("*tfevents*"))

        def copy_events(*args, **kwargs):
            if "--recursive" in args:
                shutil.copy2(event_file, Path(args[-1]) / event_file.name)
            return mock.Mock(returncode=0)

        with mock.patch.dict(os.environ, RESOLVED_CONFIG=str(self.config)), \
                mock.patch.object(backup, "_aws", side_effect=copy_events):
            result = backup.verify(run_name="run", expected_step=42, proof=self._proof())
        self.assertTrue(result["checkpoints"].startswith("verified"), result)
        self.assertIn("train/loss", result["tensorboard"])
        self.assertNotIn("val", result["tensorboard"])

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
