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
from nano_pi0.checkpoint_selection import select_checkpoint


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

    def _write_rollout_config(self, *, tensorboard=False, steps=42, interval=21, budget=2):
        """Write a minimal regular training config with automatic evaluation enabled."""
        self.config.write_text(
            f'num_steps: {steps}\ncheckpoint:\n  save_dir: {self.root}/checkpoints\n'
            f'  save_every_n_steps: {interval}\n'
            f'tensorboard:\n  enabled: {str(tensorboard).lower()}\n  log_dir: {self.root}/runs\n'
            'wandb:\n  enabled: false\n'
            'dataset:\n  root: datasets/libero_spatial\n  tasks: [task_a, task_b]\n'
            f'rollout:\n  enabled: true\n  num_evaluations: {budget}\n  trials_per_task: 2\n  seed: 42\n'
            '  num_envs: 2\n  batch_size: 2\n  max_env_steps: 20\n  execute_action_steps: 5\n  num_action_steps: 5\n'
        )

    def _write_evaluation_fixture(self, *, run_name='run', steps=(21, 42), mutate=None):
        """Create complete auto-evaluation artifacts matching checkpoint_evaluation."""
        output = self.root / 'outputs/evaluation' / run_name
        checkpoints = output / 'checkpoints'
        checkpoints.mkdir(parents=True)
        (self.latest.parent / 'step_00000001.pt').write_bytes(b'early safety save')
        protocol = {
            'trials_per_task': 2, 'seed': 42, 'num_envs': 2, 'batch_size': 2,
            'max_env_steps': 20, 'execute_action_steps': 5, 'num_action_steps': 5,
        }
        manifest_records = []
        result_records = []
        all_trials = []
        files = {}
        for index, step in enumerate(steps):
            path = self.latest.parent / f'step_{step:08d}.pt'
            path.write_bytes(f'snapshot {step}'.encode())
            sha256 = backup.digest(path)
            filename = path.name
            wins = 2 if step == steps[-1] else 0
            trials = []
            for task, successes in [('task_a', 1), ('task_b', wins)]:
                for state in range(2):
                    success = state < successes
                    trials.append({
                        'task': task,
                        'state_index': state,
                        'env_seed': 100 + len(trials),
                        'policy_seed': 200 + len(trials),
                        'success': success,
                        'steps': 3 if success else 20,
                        'exit_reason': 'success' if success else 'step_limit',
                        'evaluation_run_id': run_name,
                        'checkpoint_name': filename,
                        'checkpoint_step': step,
                        'checkpoint_sha256': sha256,
                        'checkpoint_run_id': run_name,
                    })
            summary = {
                'overall': {'successes': 1 + wins, 'trials': 4, 'success_rate': (1 + wins) / 4},
                'per_task': {
                    'task_a': {'successes': 1, 'trials': 2, 'success_rate': 0.5},
                    'task_b': {'successes': wins, 'trials': 2, 'success_rate': wins / 2},
                },
            }
            if mutate:
                mutate(protocol, trials, summary)
            trial_file = f'checkpoints/checkpoint-{index:03d}-step-{step:08d}-{sha256[:12]}.json'
            record = {
                'checkpoint': str(path),
                'filename': filename,
                'checkpoint_run_id': run_name,
                'step': step,
                'sha256': sha256,
                'protocol': protocol,
                'duration_sec': 1.0,
                'summary': summary,
                'trials_file': trial_file,
            }
            manifest_records.append({
                'path': str(path),
                'filename': filename,
                'step': step,
                'checkpoint_run_id': run_name,
                'sha256': sha256,
            })
            result_records.append(record)
            checkpoint_record = (output / trial_file)
            checkpoint_record.write_text(json.dumps({**record, 'trials': trials}))
            files[trial_file] = checkpoint_record.read_bytes()
            all_trials.extend(trials)
        manifest = {
            'run_id': run_name,
            'created_at': '2026-01-01T00:00:00+00:00',
            'checkpoints': manifest_records,
            'protocol': protocol,
        }
        results = {
            'run_id': run_name,
            'created_at': '2026-01-01T00:00:00+00:00',
            'protocol': protocol,
            'checkpoints': result_records,
        }
        best = select_checkpoint(results=results)
        files.update({
            'manifest.json': json.dumps(manifest).encode(),
            'results.json': json.dumps(results).encode(),
            'trials.jsonl': ''.join(
                json.dumps(trial) + '\n' for trial in all_trials).encode(),
            'best_checkpoint.json': json.dumps(best).encode(),
        })
        (output / 'manifest.json').write_bytes(files['manifest.json'])
        (output / 'results.json').write_bytes(files['results.json'])
        (output / 'trials.jsonl').write_bytes(files['trials.jsonl'])
        (output / 'best_checkpoint.json').write_bytes(files['best_checkpoint.json'])
        return output, files

    def test_evaluation_artifacts_sync_and_final_proof_binding(self):
        """Sync partial evaluation output, then require and bind final artifacts."""
        self.enterContext(mock.patch.object(backup, 'REPO', self.root))
        self._write_rollout_config()
        self.latest.write_bytes(b'local checkpoint')
        (self.latest.parent / 'step_00000001.pt').write_bytes(b'first snapshot')
        partial = self.root / 'outputs/evaluation/run'
        partial.mkdir(parents=True)
        (partial / 'manifest.json').write_text('{"partial": true}')
        destination = f's3://{backup._bucket()}/runs/run/evaluation/'
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 42}
        with mock.patch.dict(sys.modules, torch=torch), \
                mock.patch.object(backup, '_aws') as aws:
            backup.sync(config_path=self.config, run_name='run')
            aws.assert_any_call(
                's3', 'sync', str(partial), destination,
                '--exclude', '*.tmp', '--only-show-errors')
            aws.reset_mock()
            with self.assertRaises(FileNotFoundError):
                backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            aws.assert_not_called()
            self.assertFalse(self.proof.exists())

        shutil.rmtree(partial)
        output, files = self._write_evaluation_fixture()
        with mock.patch.dict(sys.modules, torch=torch), \
                mock.patch.object(backup, '_aws') as aws:
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
            aws.assert_any_call(
                's3', 'cp', str(output), destination, '--recursive',
                '--exclude', '*.tmp', '--only-show-errors')
        proof = json.loads(self.proof.read_text())
        self.assertEqual(proof['run_name'], 'run')
        self.assertEqual(proof['global_step'], 42)
        self.assertEqual(proof['sha256'], backup.digest(self.latest))
        evaluation = proof['evaluation']
        for name, key in (
            ('manifest.json', 'manifest_sha256'),
            ('results.json', 'results_sha256'),
            ('trials.jsonl', 'trials_sha256'),
            ('best_checkpoint.json', 'best_checkpoint_sha256'),
        ):
            self.assertEqual(evaluation[key], hashlib.sha256(files[name]).hexdigest())
        self.assertEqual(len(evaluation['checkpoints_sha256']), 64)
        self.assertEqual(len(proof['snapshots']), 3)  # Includes the unscored safety save.

    def test_budget_limits_evaluation_but_not_snapshot_backup(self):
        """Verify both scored checkpoints while retaining all four scheduled saves."""
        self.enterContext(mock.patch.object(backup, 'REPO', self.root))
        self._write_rollout_config(steps=40, interval=10, budget=2)
        self.latest.write_bytes(b'local checkpoint')
        self._write_evaluation_fixture(steps=(20, 40))
        for step in (10, 30):
            (self.latest.parent / f'step_{step:08d}.pt').write_bytes(b'unscored')
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 40}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws'):
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
        proof = json.loads(self.proof.read_text())
        self.assertIn('evaluation', proof)
        self.assertEqual(len(proof['snapshots']), 5)

    def test_single_step_evaluation_includes_the_safety_save(self):
        """Step one is evaluated when it is final even if not scheduled."""
        self.enterContext(mock.patch.object(backup, 'REPO', self.root))
        self._write_rollout_config(steps=1)
        self.latest.write_bytes(b'local checkpoint')
        self._write_evaluation_fixture(steps=(1,))
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 1}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws'):
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
        self.assertIn('evaluation', json.loads(self.proof.read_text()))

    def test_large_evaluation_uses_one_transfer_and_compact_proof(self):
        """Keep 500 snapshots plus their evaluation below Linux's per-argument limit."""
        self.enterContext(mock.patch.object(backup, 'REPO', self.root))
        self._write_rollout_config(steps=500, interval=1, budget=500)
        self.latest.write_bytes(b'local checkpoint')
        output, _ = self._write_evaluation_fixture(steps=range(1, 501))
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 500}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws') as aws:
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
        self.assertLess(self.proof.stat().st_size, 128 * 1024)
        transfers = [call for call in aws.call_args_list if call.args[2].startswith(str(output))]
        self.assertEqual(len(transfers), 1)

    def test_verify_evaluation_rejects_tampering(self):
        """Check S3 bytes, exact ranking and identities even with recomputed report hashes."""
        self.enterContext(mock.patch.object(backup, 'REPO', self.root))
        self._write_rollout_config()
        self.latest.write_bytes(b'local checkpoint')
        output, files = self._write_evaluation_fixture()
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 42}
        with mock.patch.dict(sys.modules, torch=torch), mock.patch.object(backup, '_aws'):
            backup.sync(config_path=self.config, run_name='run', final_proof=self.proof)
        proof = json.loads(self.proof.read_text())

        def training_digest(uri):
            if uri.endswith('train-config.yaml'):
                return backup.digest(self.config)
            return backup.digest(self.latest.parent / Path(uri).name)

        def download(*args):
            self.assertEqual(args[:3], ('s3', 'sync', f's3://{backup._bucket()}/runs/run/evaluation/'))
            shutil.copytree(output, args[3], dirs_exist_ok=True)

        self.enterContext(mock.patch.dict(os.environ, RESOLVED_CONFIG=str(self.config)))
        self.enterContext(mock.patch.object(backup, '_s3_digest', side_effect=training_digest))
        aws = self.enterContext(mock.patch.object(backup, '_aws', side_effect=download))
        result = backup.verify(run_name='run', expected_step=42, proof=proof)
        self.assertTrue(result['evaluation'].startswith('verified'), result)
        aws.assert_called_once()
        missing = dict(proof)
        del missing['evaluation']
        result = backup.verify(run_name='run', expected_step=42, proof=missing)
        self.assertIn('missing evaluation verification', result['checkpoints'])
        for name, original in files.items():
            with self.subTest(name=name):
                (output / name).write_bytes(original + b' ')
                result = backup.verify(run_name='run', expected_step=42, proof=proof)
                self.assertIn('SHA-256 mismatch', result['evaluation'])
                (output / name).write_bytes(original)

        for name, field, value, message in (
            ('best_checkpoint.json', 'ranking', [], 'results ranking'),
            ('manifest.json', 'step', 1, 'manifest'),
            ('manifest.json', 'sha256', '0' * 64, 'manifest'),
            ('results.json', 'step', 1, 'training snapshot'),
            ('results.json', 'sha256', '0' * 64, 'training snapshot'),
        ):
            with self.subTest(name=name, field=field):
                data = json.loads(files[name])
                if field == 'ranking':
                    data[field] = value
                else:
                    data['checkpoints'][0][field] = value
                changed = {name: data}
                if name == 'results.json':
                    changed['best_checkpoint.json'] = select_checkpoint(results=data)
                hashes = dict(proof['evaluation'])
                for path, report in changed.items():
                    (output / path).write_text(json.dumps(report))
                    hashes[f'{Path(path).stem}_sha256'] = backup.digest(output / path)
                result = backup.verify(run_name='run', expected_step=42,
                                       proof={**proof, 'evaluation': hashes})
                self.assertIn(message, result['evaluation'])
                for path in changed:
                    (output / path).write_bytes(files[path])

    def test_evaluation_rejects_consistent_but_incorrect_reports(self):
        """Regenerate all report copies and rankings around the same incorrect data."""
        self._write_rollout_config()
        config = yaml.safe_load(self.config.read_text())
        for case, message, mutate in (
            ('wrong seed', 'protocol', lambda p, t, s: p.update(seed=43)),
            ('missing key', 'protocol', lambda p, t, s: p.pop('batch_size')),
            ('extra key', 'protocol', lambda p, t, s: p.update(enabled=True)),
            ('float count', 'protocol', lambda p, t, s: p.update(num_envs=2.0)),
            ('wrong task', 'task/state', lambda p, t, s: t[0].update(task='unknown')),
            ('duplicate state', 'task/state', lambda p, t, s: t[0].update(state_index=1)),
            ('extra state', 'task/state', lambda p, t, s: t[0].update(state_index=2)),
            ('boolean state', 'task/state', lambda p, t, s: t[0].update(state_index=False)),
            ('missing state', 'task/state', lambda p, t, s: t.pop()),
            ('integer success', 'boolean', lambda p, t, s: t[0].update(success=1)),
            ('task wins', 'summary', lambda p, t, s: s['per_task']['task_a'].update(successes=0)),
            ('task rate', 'summary', lambda p, t, s: s['per_task']['task_a'].update(success_rate=0.0)),
            ('total wins', 'summary', lambda p, t, s: s['overall'].update(successes=2)),
            ('total rate', 'summary', lambda p, t, s: s['overall'].update(success_rate=0.5)),
        ):
            with self.subTest(case=case):
                output, _ = self._write_evaluation_fixture(steps=(42,), mutate=mutate)
                snapshot = self.latest.parent / 'step_00000042.pt'
                proof = {
                    'run_name': 'run', 'global_step': 42,
                    'snapshots': [{'filename': snapshot.name, 'sha256': backup.digest(snapshot)}],
                }
                with self.assertRaisesRegex(ValueError, message):
                    backup.evaluation_proof(source=output, proof=proof, config=config)
                shutil.rmtree(output)

    def test_real_evaluation_output_matches_backup_proof(self):
        """Run the real evaluator and selector with fake policy inference and no network."""
        import torch
        from nano_pi0 import checkpoint_evaluation as evaluator
        from tests.test_checkpoint_evaluation import make_config, make_checkpoint, fake_trials

        config = make_config(num_steps=4)
        config['rollout']['enabled'] = True
        config['checkpoint']['save_every_n_steps'] = 2
        directory = self.root / 'outputs/checkpoints/train-run'
        directory.mkdir(parents=True)
        proof = {'run_name': 'train-run', 'global_step': 4, 'snapshots': []}
        for step in (1, 2, 4):
            path = make_checkpoint(path=directory / f'step_{step:08d}.pt', step=step,
                                   config=config, completed=step == 4)
            proof['snapshots'].append({'filename': path.name, 'sha256': backup.digest(path)})
        policy = {'model': 'policy-1', 'normalizer': None, 'task_files': {}}
        trials = fake_trials(model=policy['model'], settings=config['rollout'])
        with (
            mock.patch.object(evaluator, 'PROJECT_ROOT', self.root),
            mock.patch.object(evaluator, 'load_policy', return_value=policy),
            mock.patch.object(evaluator, 'evaluate_rollouts', return_value=trials),
        ):
            result = evaluator.evaluate_training_run(
                config=config, run_id='train-run', device=torch.device('cpu'), tracking=None, tensorboard=None,
            )
        source = Path(result['run_dir'])
        proof['evaluation'] = backup.evaluation_proof(source=source, proof=proof, config=config)
        self.assertEqual(backup.evaluation_proof(source=source, proof=proof, config=config), proof['evaluation'])

    def test_prepare_evaluation_syncs_forces_latest_and_verifies_snapshots(self):
        """Prepare remote evaluation by syncing, force-copying latest and checking S3."""
        self.enterContext(mock.patch.object(backup, 'REPO', self.root))
        self._write_rollout_config()
        self.latest.write_bytes(b'local checkpoint')
        snapshot = self.latest.parent / 'step_00000001.pt'
        snapshot.write_bytes(b'first snapshot')
        torch = mock.Mock()
        torch.load.return_value = {'run_id': 'run', 'global_step': 42}
        calls = []

        def record_aws(*args, **kwargs):
            calls.append(args)
            return mock.Mock(returncode=0)

        bucket = backup._bucket()
        digests = {
            f's3://{bucket}/runs/run/train-config.yaml': backup.digest(self.config),
            f's3://{bucket}/checkpoints/run/latest.pt': backup.digest(self.latest),
            f's3://{bucket}/checkpoints/run/{snapshot.name}': backup.digest(snapshot),
        }
        with mock.patch.dict(sys.modules, torch=torch), \
                mock.patch.object(backup, '_aws', side_effect=record_aws), \
                mock.patch.object(backup, '_s3_digest', side_effect=digests.__getitem__):
            proof = backup.verify_training_snapshots(
                config_path=self.config, run_name='run')
        self.assertEqual(proof['global_step'], 42)
        sync_index = next(
            index for index, args in enumerate(calls)
            if args[:2] == ('s3', 'sync') and args[2] == str(self.latest.parent))
        latest_copy = next(
            index for index, args in enumerate(calls)
            if args[:2] == ('s3', 'cp')
            and args[3] == f's3://{bucket}/checkpoints/run/latest.pt')
        self.assertGreater(latest_copy, sync_index)

        with mock.patch.dict(sys.modules, torch=torch), \
                mock.patch.object(backup, '_aws', side_effect=record_aws), \
                mock.patch.object(
                    backup,
                    '_s3_digest',
                    side_effect=lambda uri: (
                        '0' * 64
                        if uri.endswith(snapshot.name)
                        else digests[uri]
                    ),
                ):
            with self.assertRaisesRegex(RuntimeError, 'SHA-256 mismatch'):
                backup.verify_training_snapshots(
                    config_path=self.config, run_name='run')

        with mock.patch.object(
            backup,
            'verify_training_snapshots',
            return_value={'run_name': 'run', 'global_step': 42},
        ) as helper:
            self.assertEqual(backup.main(argv=[
                'prepare-evaluation',
                '--config', str(self.config),
                '--run-name', 'run',
            ]), 0)
            helper.assert_called_once_with(config_path=self.config, run_name='run')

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
