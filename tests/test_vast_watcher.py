"""Offline integration checks for launch ownership, handoff and final verification."""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/commands/vast-train/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import setup_run
import training_control
from workflow_common import Blocked, digest, lock, write_json

handoff = importlib.import_module("check-handoff")


class WatcherTest(unittest.TestCase):
    def setUp(self):
        """Isolate all external commands and generated state from real rentals."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.script = self.root / "watcher.sh"
        self.script.write_text((SCRIPTS / "local-watcher.sh").read_text())
        self.setup = self.root / "setup.env"
        self.setup.write_text(
            "INSTANCE_ID=123\nINSTANCE_LABEL=test\nSSH_HOST=example\nSSH_PORT=22\n"
            "CHECKPOINT_EVERY=2\nSTEPS=4\nWATCHER_ASSUME_STARTED=yes\nWATCHER_DRY_RUN=yes\n"
            "POLL_SECONDS=0.1\nVERIFY_ATTEMPTS=1\nVAST_API_KEY=test\n")
        self.state = {"run": {"run_dir": str(self.root), "instance_id": 123},
                      "setup_sha256": digest(self.setup), "watcher_sha256": digest(self.script)}
        self.command("vastai", "exit 99")
        self.command("ssh", "exit 1")
        self.command("uv", "exit 1")
        env = mock.patch.dict(os.environ, {
            "PATH": f"{self.root}:{os.environ['PATH']}", "UV": str(self.root / "uv"),
            "TEST_ROOT": str(self.root), "DESTROY_ON_BACKUP_FAILURE": "no"})
        env.start()
        self.addCleanup(env.stop)

    def command(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o700)

    def test_initialization_failure_blocks_launch_before_intent(self):
        self.setup.write_text("INSTANCE_ID=123\n")
        self.state["setup_sha256"] = digest(self.setup)
        (self.root / "watcher.initialized").write_text("1 123")
        journal = mock.Mock()
        with mock.patch.object(setup_run, "ensure_forwarding"):
            with self.assertRaisesRegex(Blocked, "initialization"):
                setup_run.launch(journal=journal, state=self.state, save=mock.Mock())
        journal.run.assert_not_called()
        self.assertNotIn("training_launch_requested", self.state)

    def test_acknowledgement_without_lock_is_rejected(self):
        self.script.write_text('echo "$$ 123" > "$1/watcher.initialized"\nexec sleep 30\n')
        self.state["watcher_sha256"] = digest(self.script)
        with self.assertRaisesRegex(Blocked, "retain its lock"):
            setup_run.ensure_watcher(journal=mock.Mock(), state=self.state)

    def test_live_watcher_uses_remote_proof_and_local_step(self):
        self.command("ssh", '''
case "${!#}" in
  *backup-final-succeeded*) exit 0 ;;
  *backup-final-proof*) echo proof ;;
  *"cat "*run-name*) echo run1 ;;
  *) exit 1 ;;
esac
''')
        self.command("uv", '''
[[ $* == *"verify --run-name run1 --proof proof --expected-step 4" ]] || exit 1
echo '{"checkpoints":"verified","tensorboard":"verified"}'
''')
        watcher = setup_run.ensure_watcher(journal=mock.Mock(), state=self.state)
        try:
            self.assertFalse((self.root / "watcher.ready").exists())
            with self.assertRaisesRegex(Blocked, "lock already held"):
                setup_run.ensure_watcher(journal=mock.Mock(), state=self.state)
            self.command("ssh", '''
case "${!#}" in
  *COMPLETED*) echo COMPLETED=yes ;;
  *backup-final-succeeded*) exit 0 ;;
  *backup-final-proof*) echo proof ;;
  *run-name*) echo run1 ;;
  *) exit 1 ;;
esac
''')
            self.assertEqual(watcher.wait(timeout=5), 0)
            self.assertIn("final_cleanup_status: dry_run", (self.root / "report.txt").read_text())
        finally:
            watcher.kill()
            watcher.wait()

    def test_disabled_tensorboard_watcher_still_verifies_backup(self):
        """Report the opt-out only after the normal proof and step verification."""
        self.setup.write_text(self.setup.read_text() + 'TB_ENABLED=no\nTB_URL=http://localhost:6006/\n')
        self.command('ssh', '''
case "${!#}" in
  *COMPLETED*) echo COMPLETED=yes ;;
  *backup-final-succeeded*) exit 0 ;;
  *backup-final-proof*) echo proof ;;
  *run-name*) echo run1 ;;
  *) exit 1 ;;
esac
''')
        self.command('uv', '''
[[ $* == *"verify --run-name run1 --proof proof --expected-step 4" ]] || exit 1
echo '{"checkpoints":"verified","tensorboard":"not_applicable: TensorBoard disabled"}'
''')
        subprocess.run(['bash', str(self.script), str(self.root)], check=True, timeout=5, capture_output=True)
        report = (self.root / 'report.txt').read_text()
        self.assertIn('tensorboard_url: disabled', report)
        self.assertIn('tensorboard_verification: not_applicable: TensorBoard disabled', report)
        self.assertIn('final_cleanup_status: dry_run', report)

    def test_failed_training_backup_blocks_post_training_cleanup(self):
        """An unverified completed optimizer run must not be treated as failed training."""
        self.command('ssh', '''
case "${!#}" in
  *COMPLETED*) printf 'FAILED=yes\\nTRAINING_BACKUP=pending\\n' ;;
  *backup-final-succeeded*) exit 0 ;;
  *) exit 1 ;;
esac
''')
        result = subprocess.run(['bash', str(self.script), str(self.root)], timeout=5, capture_output=True)
        self.assertEqual(result.returncode, 1)
        report = (self.root / 'report.txt').read_text()
        self.assertIn('pre_evaluation_training_backup: pending', report)
        self.assertIn('final_cleanup_status: refused_verification_failed', report)

    def test_abandoned_launch_needs_both_locks_and_no_runner_evidence(self):
        """Simulate a killed driver before dispatch, without an SSH server or rental."""
        script = self.script.read_text()
        reconcile = script[script.index('reconcile_unstarted_launch() ('):script.index('wait_for_backup_final() {')]
        state = {'training_launch_requested': True, 'instance_id': 123, 'status': 'awaiting_handoff',
                 'run': {'instance_id': 123, 'label': 'test'}}
        write_json(path=self.root / 'state.json', value=state)
        command = reconcile + '''
ITERATION_DIR=$TEST_ROOT REMOTE_STATE=$TEST_ROOT INSTANCE_ID=123 INSTANCE_LABEL=test
ssh_remote() { bash -c "$1"; }
reconcile_unstarted_launch
'''
        def check():
            return subprocess.run(['bash', '-c', command], timeout=3).returncode

        with lock(self.root / 'driver.lock'):
            self.assertNotEqual(check(), 0)
        for name in ('runner-requested', 'run-status', 'completed', 'train-pane', 'runner-pid'):
            marker = self.root / name
            marker.touch()
            self.assertNotEqual(check(), 0)
            self.assertFalse((self.root / 'failed').exists())
            marker.unlink()
        self.assertEqual(check(), 0)
        self.assertTrue((self.root / 'failed').exists())

    def test_live_watcher_control_checks_lock_identity(self):
        watcher = setup_run.ensure_watcher(journal=mock.Mock(), state=self.state)
        try:
            self.assertEqual(training_control.watcher_status(directory=self.root, identity=123), 'live')
            self.assertEqual(training_control.watcher_status(directory=self.root, identity=124), 'unknown')
        finally:
            watcher.kill()
            watcher.wait()

    def test_final_wait_counts_stalled_ssh(self):
        self.command("ssh", "exec sleep 30")
        script = self.script.read_text()
        wait = script[script.index("wait_for_backup_final() {"):script.index("verify_run() {")]
        result = subprocess.run(["bash", "-c", wait + "\nwait_for_backup_final 1"],
                                capture_output=True, timeout=4)
        self.assertEqual(result.returncode, 1)

    def test_handoff_requires_recent_heartbeat_and_success(self):
        """Execute the actual remote marker probe locally with a fake tmux."""
        self.command("tmux", '[[ $3 == =train || $3 == =ckpt-bkp || $3 == =nano-pi0-tb-1 ]]')
        self.command("ssh", 'exec bash -c "${!#}"')
        self.command("curl", "exit 0")
        config = {key: "" for key in handoff.SETUP_KEYS}
        config.update(REMOTE_STATE=str(self.root), TB_SESSION="nano-pi0-tb-1")
        (self.root / "run-status").write_text("running")
        for name in ("backup-running", "backup-artifact-ready", "backup-last-succeeded", "backup-heartbeat"):
            (self.root / name).touch()

        def status(settings):
            with mock.patch.object(handoff, "watcher_condition", return_value={"status": "passed"}):
                return handoff.check_once(run_dir=self.root, config=settings,
                                          deadline=handoff.Deadline(seconds=5))["status"]

        self.assertEqual(status(config), "ready")
        self.command('curl', 'exit 1')
        self.assertEqual(status(config), 'not_ready')
        with self.assertRaisesRegex(ValueError, 'TB_SESSION'):
            handoff.load_setup(run_dir=self.root, deadline=handoff.Deadline(seconds=5))
        self.setup.write_text(self.setup.read_text() + f'TB_ENABLED=no\nREMOTE_STATE={self.root}\n')
        disabled = handoff.load_setup(run_dir=self.root, deadline=handoff.Deadline(seconds=5))
        with mock.patch.object(handoff, 'command_condition', side_effect=AssertionError):
            self.assertEqual(status(disabled), 'ready')
        self.command('curl', 'exit 0')
        for settings in (config, disabled):
            for name in ("backup-heartbeat", "backup-last-succeeded"):
                old = time.time() - 301
                os.utime(self.root / name, (old, old))
                self.assertEqual(status(settings), "not_ready")
                (self.root / name).touch()
