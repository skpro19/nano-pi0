"""Exercise timing, history and S3 cutoffs without real network or cloud services."""

from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / '.agents/commands/vast-train/scripts'
sys.path.insert(0, str(SCRIPTS))

import machine_history
import policy
import provision
from workflow_common import Blocked, Journal


class NetworkGateTest(unittest.TestCase):
    def gate(self, mode):
        """Use a local curl stand-in and an isolated test file even during concurrent tests."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            curl = root / 'curl'
            curl.write_text('''#!/bin/bash
case "$*" in
  *DELETE*) echo '204 ' ;;
  *speed_upload*)
    case "$MODE" in
      failed) exit 1 ;;
      slow) echo '200 512' ;;
      *) echo '200 1048576' ;;
    esac ;;
  *)
    case "$MODE" in
      missing) exit 1 ;;
      latency) echo '200 0.1 0.2 0.3 6.0' ;;
      *) echo '200 0.1 0.2 0.3 0.4' ;;
    esac ;;
esac
''')
            curl.chmod(0o700)
            script = (SCRIPTS / 'network-gate.sh').read_text().replace('/tmp/.netgate-test.bin', str(root / 'bin'))
            env = {'MODE': mode, 'PATH': temp + ':' + os.defpath, 'S3_PRESIGNED_PUT': 'fake-put',
                   'S3_PRESIGNED_DELETE': 'fake-delete'}
            return subprocess.run(['bash', '-s'], input=script, capture_output=True, env=env, text=True, timeout=10)

    def test_unreachable_sample_counts_exit_early(self):
        for mode, reason, count in [('missing', 'request failed', 4), ('failed', 'upload failed', 3)]:
            with self.subTest(mode=mode):
                result = self.gate(mode)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout.count(reason), count)
                self.assertIn('REJECTED:', result.stdout)

    def test_median_impossible_without_remaining_attempts(self):
        for mode, reason in [('slow', '2 uploads below'), ('latency', '4 S3 PUTs above')]:
            with self.subTest(mode=mode):
                result = self.gate(mode)
                self.assertEqual(result.returncode, 1)
                self.assertIn(reason, result.stdout)

    def test_passing_report_parses_and_unknown_exit_blocks(self):
        journal = mock.Mock()
        signing = mock.Mock(stdout='{"put_object":"put","delete_object":"delete"}')
        journal.run.side_effect = [signing, self.gate('pass'), signing, mock.Mock(stdout='', returncode=255)]
        with mock.patch.object(provision, 'ssh_args', return_value=['ssh']):
            result = provision.network_gate(journal=journal, run={}, directory=Path('logs'))
            self.assertEqual(result, {'passed': True, 'latency_ms': 400, 'upload_kbps': 1024})
            with self.assertRaises(Blocked):
                provision.network_gate(journal=journal, run={}, directory=Path('logs'))


class ProvisionProgressTest(unittest.TestCase):
    def test_budget_limits_work_not_cleanup(self):
        journal = mock.Mock()
        with mock.patch.object(provision.time, 'monotonic', side_effect=[20, 24]):
            budget = provision.BoundedJournal(journal=journal, deadline=23, stage='test')
            budget.run(args=['fake'], timeout=90)
            journal.run.assert_called_once_with(args=['fake'], timeout=3)
            with self.assertRaises(Blocked):
                budget.run(args=['fake'])
        journal.run(args=['cleanup'], timeout=60)
        self.assertEqual(journal.run.call_count, 2)

    def test_startup_rechecks_identity(self):
        journal = provision.BoundedJournal(journal=mock.Mock(), deadline=float('inf'), stage='test')
        with mock.patch.object(provision, 'instances', return_value=[{'id': 42, 'label': 'wrong'}]), \
                mock.patch.object(provision.time, 'sleep'), self.assertRaises(Blocked):
            provision.wait_for_start(journal=journal, record={'actual_status': 'starting'},
                                     attempt={'instance_id': 42, 'label': 'right'})

    def test_machine_results_expire_and_do_not_revive_old_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with mock.patch.object(machine_history.time, 'time', return_value=100):
                machine_history.record_result(directory=root, machine=1, outcome='passed', upload_kbps=2000,
                                              pcie_gbps=23, latency_ms=900, startup_seconds=20)
            self.assertEqual(machine_history.recent_results(directory=root, epoch=101)[1]['success_rate'], 1)
            with mock.patch.object(machine_history.time, 'time', return_value=102):
                machine_history.record_result(directory=root, machine=1, outcome='hardware')
            self.assertEqual(machine_history.recent_results(directory=root, epoch=103)[1]['outcome'], 'hardware')
            expiry = 102 + policy.COOLDOWN_SECONDS['hardware']
            self.assertEqual(machine_history.recent_results(directory=root, epoch=expiry), {})

    def test_named_progress_does_not_expose_raw_offers_or_signed_urls(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stderr(io.StringIO()) as console:
            root = Path(temp)
            journal = Journal(directory=root)
            journal.set_stage(text='Provision')
            journal.run(args=[sys.executable, '-c', "print('offer-data https://example.invalid/?signature=private')"],
                        description='Search offers', log_path=root / 'offers.log', console_output=False)
            journal.finish_stage()
            self.assertIn('Search offers', console.getvalue())
            self.assertIn('Finished: Provision', console.getvalue())
            self.assertNotIn('offer-data', console.getvalue())
            self.assertIn('offer-data', (root / 'offers.log').read_text())
            self.assertNotIn('private', (root / 'offers.log').read_text())
