"""Offline checks for the pre-evaluation backup barrier in the remote wrapper."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / '.agents/commands/vast-train/scripts'


class EvaluationBackupGateTest(unittest.TestCase):
    """Execute the real wrapper against fake helper and sleep commands."""

    def setUp(self):
        """Create an isolated remote layout and offline command shims."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.control = self.root / '.vast-train'
        self.state = self.control / 'state'
        self.state.mkdir(parents=True)
        (self.control / 'logs').mkdir()
        (self.control / 's3-env.env').touch()
        self.config = self.control / 'train-config.yaml'
        self.config.write_text(
            'num_steps: 42\ncheckpoint:\n  save_dir: checkpoints\n'
            'tensorboard:\n  enabled: false\nwandb:\n  enabled: false\n'
            'rollout:\n  enabled: true\n'
        )
        self.helpers = self.root / 'helpers'
        self.helpers.mkdir()
        self._write_helper()
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.sleeps = self.root / 'sleeps'
        self.invocations = self.root / 'invocations.jsonl'

    def _write_helper(self):
        """Install a fake backup.py that records calls and never uses network."""
        helper = self.helpers / 'backup.py'
        helper.write_text(
            '#!/usr/bin/env python3\n'
            'import json\n'
            'import os\n'
            'from pathlib import Path\n'
            'import sys\n'
            'root = Path(os.environ["FAKE_ROOT"])\n'
            'args = sys.argv[1:]\n'
            'with (root / "invocations.jsonl").open("a", encoding="utf-8") as stream:\n'
            '    stream.write(json.dumps(args) + "\\n")\n'
            'command = args[0]\n'
            'if command == "discover":\n'
            '    print(os.environ.get("FAKE_RUN_NAME", "run"))\n'
            'elif command == "sync":\n'
            '    if "--final-proof" in args:\n'
            '        proof = Path(args[args.index("--final-proof") + 1])\n'
            '        proof.write_text(\'{"final": true}\\n\', encoding="utf-8")\n'
            'elif command == "prepare-evaluation":\n'
            '    count_path = root / "prepare-count"\n'
            '    count = int(count_path.read_text()) + 1 if count_path.exists() else 1\n'
            '    count_path.write_text(str(count), encoding="utf-8")\n'
            '    if count <= int(os.environ.get("FAKE_PREPARE_FAILURES", "0")):\n'
            '        print(\'{"error":"transient"}\', file=sys.stderr)\n'
            '        raise SystemExit(1)\n'
            '    sys.stdout.write("HUGE_PROOF_MARKER_" + "x" * 200000 + "\\n")\n'
            'else:\n'
            '    raise SystemExit(2)\n'
        )
        helper.chmod(0o700)

    def _write_sleep(self, *, body):
        """Place a controllable sleep ahead of system commands on PATH."""
        sleep = self.bin / 'sleep'
        sleep.write_text(
            '#!/bin/bash\n'
            f'printf \'%s\\n\' "$1" >> "{self.sleeps}"\n'
            + body
        )
        sleep.chmod(0o700)

    def _run_wrapper(self, *, sleep_body, prepare_failures=0, timeout=10):
        """Run the wrapper with no network and return its completed process."""
        self._write_sleep(body=sleep_body)
        wrapper = (SCRIPTS / 'ckpt-bkp-wrapper.sh').read_text()
        wrapper = wrapper.replace(
            '/workspace/nano-pi0/.agents/commands/vast-train/scripts', str(self.helpers))
        wrapper = wrapper.replace('/workspace/nano-pi0', str(self.root))
        wrapper = wrapper.replace('/root/.local/bin/uv run --locked python', sys.executable)
        env = {
            **os.environ,
            'PATH': f'{self.bin}:{os.environ["PATH"]}',
            'CONFIG_PATH': str(self.config),
            'FAKE_ROOT': str(self.root),
            'FAKE_PREPARE_FAILURES': str(prepare_failures),
        }
        return subprocess.run(
            ['bash', '-c', wrapper], capture_output=True, text=True,
            env=env, timeout=timeout, cwd=self.root)

    def _invocations(self):
        """Return fake backup.py calls in execution order."""
        if not self.invocations.is_file():
            return []
        return [
            json.loads(line)
            for line in self.invocations.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]

    def _sleep_values(self):
        """Return every sleep duration requested by the wrapper."""
        if not self.sleeps.is_file():
            return []
        return self.sleeps.read_text(encoding='utf-8').splitlines()

    def _completion_sleep_body(self):
        """Finish the wrapper once the verified barrier has gone through a 120s sleep."""
        return (
            f'if [ "$1" = 120 ] && '
            f'[ -f "{self.state}/training-backup-verified" ]; then\n'
            f'  printf \'succeeded 0\\n\' > "{self.state}/completed"\n'
            'fi\n'
        )

    def test_barrier_runs_once_before_terminal_final_sync_and_hides_proof(self):
        """Verify, then run the independent final sync exactly once."""
        (self.state / 'training-completed').write_text('run\n')
        result = self._run_wrapper(sleep_body=self._completion_sleep_body())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.state / 'training-backup-verified').read_text(), 'run\n')
        self.assertTrue((self.state / 'backup-final-succeeded').is_file())
        self.assertEqual((self.state / 'backup-final-proof').read_text(), '{"final": true}\n')
        self.assertEqual(self._sleep_values(), ['120'])
        calls = self._invocations()
        commands = [call[0] for call in calls]
        self.assertEqual(commands, ['discover', 'prepare-evaluation', 'sync', 'sync'])
        self.assertEqual(
            calls[1],
            ['prepare-evaluation', '--config', str(self.config), '--run-name', 'run'],
        )
        self.assertIn('--final-proof', calls[3])
        self.assertNotIn('HUGE_PROOF_MARKER', result.stdout + result.stderr)
        backup_log = (self.control / 'logs/backup.log').read_text()
        self.assertNotIn('HUGE_PROOF_MARKER', backup_log)
        self.assertNotIn('runtime error', result.stderr)

    def test_normal_sleep_wakes_quickly_for_training_completed(self):
        """Leave the 120s wait as soon as training requests the barrier."""
        result = self._run_wrapper(sleep_body=(
            'if [ "$1" = 1 ] && '
            f'[ ! -f "{self.state}/training-completed" ]; then\n'
            f'  printf \'run\\n\' > "{self.state}/training-completed"\n'
            'fi\n'
            + self._completion_sleep_body()
        ))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self._sleep_values(), ['1', '120'])
        self.assertEqual((self.state / 'training-backup-verified').read_text(), 'run\n')
        commands = [call[0] for call in self._invocations()]
        self.assertEqual(commands.count('prepare-evaluation'), 1)

    def test_prepare_evaluation_retries_without_publishing_early(self):
        """Use normal 30/60s retries and mark verified only after success."""
        (self.state / 'training-completed').write_text('run\n')
        result = self._run_wrapper(
            sleep_body=self._completion_sleep_body(), prepare_failures=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self._sleep_values(), ['30', '60', '120'])
        self.assertEqual((self.state / 'training-backup-verified').read_text(), 'run\n')
        calls = [call for call in self._invocations() if call[0] == 'prepare-evaluation']
        self.assertEqual(len(calls), 3)
        self.assertEqual({tuple(call) for call in calls}, {
            ('prepare-evaluation', '--config', str(self.config), '--run-name', 'run'),
        })
        self.assertNotIn('HUGE_PROOF_MARKER', result.stdout + result.stderr)

    def test_prepare_evaluation_exhaustion_fails_closed(self):
        """Do not publish verification or continue to terminal after retry exhaustion."""
        (self.state / 'training-completed').write_text('run\n')
        result = self._run_wrapper(
            sleep_body=self._completion_sleep_body(), prepare_failures=3)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(self._sleep_values(), ['30', '60'])
        self.assertFalse((self.state / 'training-backup-verified').exists())
        self.assertFalse((self.state / 'backup-final-succeeded').exists())
        failure = json.loads((self.state / 'backup-failed').read_text())
        self.assertEqual(failure['attempts'], 3)
        self.assertEqual(failure['exit_code'], 1)
        commands = [call[0] for call in self._invocations()]
        self.assertNotIn('sync', commands)

    def test_training_completed_run_mismatch_fails_closed(self):
        """Reject a barrier request for a different run without syncing."""
        (self.state / 'training-completed').write_text('other\n')
        result = self._run_wrapper(sleep_body=self._completion_sleep_body())
        self.assertEqual(result.returncode, 1)
        self.assertTrue((self.state / 'backup-failed').is_file())
        self.assertFalse((self.state / 'training-backup-verified').exists())
        self.assertEqual([call[0] for call in self._invocations()], ['discover'])

    def test_existing_verified_marker_mismatch_fails_closed(self):
        """Reject a stale verification marker for another run."""
        (self.state / 'training-completed').write_text('run\n')
        (self.state / 'training-backup-verified').write_text('other\n')
        result = self._run_wrapper(sleep_body=self._completion_sleep_body())
        self.assertEqual(result.returncode, 1)
        self.assertTrue((self.state / 'backup-failed').is_file())
        self.assertEqual([call[0] for call in self._invocations()], ['discover'])


if __name__ == '__main__':
    unittest.main()
