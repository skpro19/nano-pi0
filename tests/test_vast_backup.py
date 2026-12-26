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
  *) echo upload >> "$ROOT/history"; exit 7 ;;
esac
''')
        self.enterContext(mock.patch.dict(os.environ, ROOT=str(self.root),
                                          PATH=f'{self.root}:/usr/bin:/bin', DOWNLOAD_RC='0'))

    def _script(self, *, name, body):
        """Place an executable ahead of real commands on the test PATH."""
        script = self.root / name
        script.write_text('#!/bin/bash\n' + body)
        script.chmod(0o700)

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
