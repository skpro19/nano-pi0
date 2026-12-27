"""Offline failure injection for the provisioning lease and training controls."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / '.agents/commands/vast-train/scripts'
sys.path.insert(0, str(SCRIPTS))

import control
import provision
import supervisor
import training_control
import workflow_common
from workflow_common import Blocked, Journal, lock, write_json


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / 'runs'
        self.directory = self.root / 'config/iteration'
        self.journal = Journal(directory=self.directory)
        self.label = 'nano-pi0-train-test'
        self.attempt = {'offer': {'id': 7}, 'instance_id': 42, 'label': self.label, 'status': 'created'}
        self.state = {'attempts': [self.attempt], 'driver_status': 'running', 'status': 'provisioning'}
        self.receipt = self.directory / f'combos/0000/attempt-01/create-{self.label}.json'
        write_json(path=self.receipt, value={'label': self.label, 'offer_id': 7, 'instance_id': 42,
                                             'outcome': 'created'})
        write_json(path=self.directory / 'manifest.json', value={'id': 'iteration', 'source': 'test.yaml',
                                                                 'git_branch': 'main', 'git_commit': 'a' * 40})
        self.save()

    def save(self):
        write_json(path=self.directory / 'state.json', value=self.state)

    def test_killed_driver_unlocks_exact_receipt_cleanup(self):
        # Isolate PATH completely: only a fake provider executable can be invoked.
        fake = self.directory / 'vastai'
        fake.write_text('''#!/bin/sh
case "$*" in
  'show instances --raw')
    if [ -e "$MARKER" ]; then echo '[]'; else echo '[{"id":42,"label":"nano-pi0-train-test"}]'; fi ;;
  'destroy instance 42 -y') echo destroyed > "$MARKER" ;;
  *) exit 1 ;;
esac
''')
        fake.chmod(0o700)
        marker = self.directory / 'destroyed'
        # Simulate loss between receipt persistence and the first successful inventory query.
        self.attempt.pop('instance_id')
        self.attempt['status'] = 'create_requested'
        self.save()
        driver = subprocess.Popen([sys.executable, '-c',
                                   "import fcntl,time; f=open('driver.lock','a'); "
                                   "fcntl.flock(f,fcntl.LOCK_EX); print('ready',flush=True); time.sleep(30)"],
                                  cwd=self.directory, stdout=subprocess.PIPE, text=True)
        with driver:
            try:
                self.assertEqual(driver.stdout.readline().strip(), 'ready')
                env = {'VAST_API_KEY': 'offline-test', 'PATH': str(self.directory), 'MARKER': str(marker)}
                with mock.patch.dict(os.environ, env, clear=True):
                    process = supervisor.start_supervisor(self.journal)
                self.assertFalse(marker.exists())
            finally:
                driver.kill()
        self.assertEqual(process.wait(timeout=15), 0, (self.directory / 'supervisor.log').read_text())
        self.assertTrue(marker.exists())
        saved = json.loads((self.directory / 'state.json').read_text())
        self.assertEqual(saved['failure_cleanup'], 'removed_and_verified')
        self.assertEqual(saved['attempts'][0]['status'], 'removed')

    def test_interrupted_create_finishes_receipt_without_resending(self):
        # Exercise the real process-group cleanup with a local, delayed fake helper.
        helper = self.directory / 'create_request.py'
        marker = self.directory / 'received'
        helper.write_text("import pathlib,sys,time; time.sleep(0.2); pathlib.Path(sys.argv[1]).write_text('ok')")
        with mock.patch.object(workflow_common, 'HELPERS', self.directory), \
                mock.patch.object(workflow_common, 'HEARTBEAT_SECONDS', 0), self.assertRaises(KeyboardInterrupt):
            workflow_common.capture_command(args=[sys.executable, str(helper), str(marker)], timeout=3,
                                            input_text=None, env=None, on_output=None,
                                            on_heartbeat=mock.Mock(side_effect=KeyboardInterrupt))
        self.assertEqual(marker.read_text(), 'ok')

    def test_after_launch_no_provisional_cleanup(self):
        (self.directory / 'driver.lock').touch()
        self.state['training_launch_requested'] = True
        self.save()
        with mock.patch.object(supervisor, 'reconcile') as cleanup:
            supervisor.supervise(self.directory)
        cleanup.assert_not_called()

    def test_receipt_mismatch_never_authorizes_destroy(self):
        self.attempt['instance_id'] = 41
        with mock.patch.object(supervisor, 'cleanup_unlaunched') as cleanup, self.assertRaises(Blocked):
            supervisor.reconcile(directory=self.directory, state=self.state, journal=self.journal)
        cleanup.assert_not_called()

    def test_control_refuses_driver_lock_and_unknown_create(self):
        with mock.patch.object(control, 'ROOT', self.root):
            with lock(self.directory / 'driver.lock'), self.assertRaises(Blocked):
                control.operate(action='stop', directory=self.directory)
            self.receipt.unlink()
            with self.assertRaises(Blocked):
                control.operate(action='recover', directory=self.directory)

    def test_inventory_mismatch_blocks_fresh_run(self):
        journal = Journal(directory=self.root / 'different/run')
        with mock.patch.object(supervisor, 'instances', return_value=[{'id': 42, 'label': 'other'}]):
            with self.assertRaisesRegex(Blocked, 'Unresolved rental'):
                supervisor.check_previous(root=self.root, journal=journal)
        with mock.patch.object(supervisor, 'instances', return_value=[]):
            supervisor.check_previous(root=self.root, journal=journal)
        self.attempt['status'] = 'create_requested'
        self.save()
        with self.assertRaisesRegex(Blocked, 'Unresolved create'):
            supervisor.check_previous(root=self.root, journal=journal)

    def test_status_is_local_and_read_only(self):
        before = sorted(self.directory.rglob('*'))
        output = io.StringIO()
        with mock.patch.object(control, 'ROOT', self.root), redirect_stdout(output), \
                mock.patch.object(Journal, 'run', side_effect=AssertionError('cloud operation')):
            control.operate(action='status', directory=self.directory)
        self.assertEqual(json.loads(output.getvalue())['last_attempt']['instance_id'], 42)
        self.assertEqual(before, sorted(self.directory.rglob('*')))

    def test_stop_needs_live_watcher_and_never_destroys(self):
        run = {'instance_id': 42, 'run_dir': str(self.directory)}
        journal = mock.Mock()
        with mock.patch.object(training_control, 'validate_run', return_value=(run, {})), \
                mock.patch.object(training_control, 'watcher_status', return_value='missing'), \
                self.assertRaisesRegex(Blocked, 'No live watcher'):
            training_control.control(action='stop', directory=self.directory, state=self.state, journal=journal)
        journal.run.assert_not_called()

    def test_verified_recovery_only_starts_watcher(self):
        run = {'instance_id': 42, 'run_dir': str(self.directory)}
        manifest = {'git_commit': 'a' * 40, 'config_sha256': 'b' * 64}
        journal = mock.Mock()
        journal.run.return_value.stdout = 'running\n'
        with mock.patch.object(training_control, 'validate_run', return_value=(run, manifest)), \
                mock.patch.object(training_control, 'watcher_status', return_value='missing'), \
                mock.patch.object(training_control, 'ssh_args', return_value=['ssh']), \
                mock.patch.object(training_control, 'ensure_watcher') as start:
            training_control.control(action='recover', directory=self.directory, state=self.state, journal=journal)
        start.assert_called_once()
        self.assertEqual(journal.run.call_count, 1)
        self.assertEqual(journal.run.call_args.kwargs['args'], ['ssh'])

    def test_three_failed_attempts_do_not_create_another(self):
        with mock.patch.object(provision, 'search_offers') as search, self.assertRaisesRegex(Blocked, 'three'):
            provision.provision(journal=self.journal, state={'attempts': [{}] * 3}, directory=self.directory,
                                commit='a' * 40, save=mock.Mock(), branch='main')
        search.assert_not_called()
