"""Offline tests for the remote Vast hardware and network gates."""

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

import compute_probe
import create_request
import hardware_gate
import provision
from workflow_common import Blocked


def load_probe():
    """Exercise the exact Python sent over SSH without launching the probe."""
    path = SCRIPTS / 'hardware-probe.sh'
    source = path.read_text().split("<<'PY'\n", 1)[1].rsplit('\nPY', 1)[0]
    namespace = {'__name__': 'probe'}
    exec(compile(source, str(path), 'exec'), namespace)
    return namespace


class CgroupTest(unittest.TestCase):
    def setUp(self):
        self.limits = load_probe()['limits']
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.child = self.root / 'group/job'
        self.child.mkdir(parents=True)
        self.v2 = f'1 2 0:1 / {self.root} rw - cgroup2 cgroup rw'

    def test_v2_checks_process_and_ancestors(self):
        for directory, quota, memory in [(self.root, 'max 100', '999'),
                                         (self.child.parent, '300 10', 'max'),
                                         (self.child, '4000 100', '100')]:
            (directory / 'cpu.max').write_text(quota)
            (directory / 'memory.max').write_text(memory)
        args = dict(memberships='0::/group/job', mounts=self.v2)
        self.assertEqual(min(self.limits(controller='cpu', **args)), 30)
        self.assertEqual(min(self.limits(controller='memory', **args)), 100)

    def test_hybrid_combined_v1_mount_and_v2_memory(self):
        mounts = self.v2 + f'\n2 3 0:2 /pool {self.root} rw - cgroup cgroup rw,cpu,cpuacct'
        args = dict(memberships='5:cpu,cpuacct:/pool/group/job\n0::/group/job', mounts=mounts)
        for directory, quota, period in [(self.root, '-1', '100'), (self.child.parent, '150', '5'),
                                         (self.child, '2400', '100')]:
            (directory / 'cpu.cfs_quota_us').write_text(quota)
            (directory / 'cpu.cfs_period_us').write_text(period)
        (self.child.parent / 'memory.max').write_text('500')
        self.assertEqual(min(self.limits(controller='cpu', **args)), 24)
        self.assertEqual(min(self.limits(controller='memory', **args)), 500)

    def test_missing_limits_never_use_a_sibling(self):
        (self.child / 'memory.max').write_text('max')
        (self.root / 'other').mkdir()
        with self.assertRaises(RuntimeError):
            list(self.limits(controller='memory', memberships='0::/other', mounts=self.v2))


class HardwareTest(unittest.TestCase):
    def setUp(self):
        self.offer = dict(cpu_cores_effective=32, cpu_ram=128000, pcie_bw=25)
        self.gpu = dict(name='RTX 4090', memory_mib=24564, power_watts=450, pcie_gen=4,
                        pcie_width=16, pcie_h2d_gbps=20, thermal_slowdown='Not Active',
                        power_brake_slowdown='Not Active', sw_thermal_slowdown='Not Active',
                        sw_power_cap='Not Active')
        self.probe = dict(cpu_model='AMD EPYC 9005', logical_cpus=32, physical_cores=32,
                          cpu_quota=None, memory_bytes=128_000_000_000,
                          workspace_available_bytes=100_000_000_000, gpus=[self.gpu])

    def test_disk_includes_margin_without_lowering_gate(self):
        payload = create_request.build_payload(label='nano-pi0-train-example')
        self.assertEqual(payload['disk'], 120.0)
        self.assertTrue(hardware_gate.evaluate(probe=self.probe, offer=self.offer)['passed'])
        self.probe['workspace_available_bytes'] -= 1
        self.assertFalse(hardware_gate.evaluate(probe=self.probe, offer=self.offer)['passed'])

    def test_gate_requires_measured_link_and_all_throttle_reasons(self):
        for key, value in [('pcie_gen', 3), ('pcie_width', 8), ('pcie_h2d_gbps', 19.99),
                           ('sw_thermal_slowdown', 'Active'), ('sw_power_cap', 'N/A')]:
            with self.subTest(key=key):
                gpu = {**self.gpu, key: value}
                self.probe['gpus'] = [gpu]
                self.assertFalse(hardware_gate.evaluate(probe=self.probe, offer=self.offer)['passed'])
                del gpu[key]
                self.assertFalse(hardware_gate.evaluate(probe=self.probe, offer=self.offer)['passed'])

    def test_gpu_uses_current_link_and_decimal_host_to_device_bandwidth(self):
        probe = load_probe()
        torch = mock.Mock()
        torch.cuda.device_count.return_value = 1
        torch.cuda.Event.return_value.elapsed_time.return_value = 800
        probe['output'] = mock.Mock(return_value='RTX 4090,24564,450,4,8,Not Active,Not Active,Active,Not Active')
        with mock.patch.dict(sys.modules, torch=torch):
            gpu = probe['probe_gpu']()
        query = probe['output'].call_args.args[0][1]
        self.assertIn('pcie.link.gen.current,pcie.link.width.current', query)
        self.assertIn('sw_thermal_slowdown', query)
        self.assertIn('sw_power_cap', query)
        self.assertEqual(gpu['sw_thermal_slowdown'], 'Active')
        self.assertEqual(gpu['pcie_width'], 8)
        self.assertAlmostEqual(gpu['pcie_h2d_gbps'], 256 * 64 * 1024**2 / 800_000_000)


class ComputeTest(unittest.TestCase):
    def setUp(self):
        self.probe = dict(
            warmup_seconds=5, duration_seconds=20.3, samples=40, batches=300,
            clock_mhz=dict(min=2100, median=2550, max=2700, mean=2500),
            utilization_pct=dict(min=90, median=99, max=100, mean=98),
            power_watts=dict(min=240, median=350, max=410, mean=345),
            temperature_c=dict(min=60, median=71, max=80, mean=70),
            bf16_tflops=dict(min=110, median=155, max=170, mean=150),
            thermal_slowdown=False, power_brake_slowdown=False)

    def test_remote_measurement_and_gate_agree(self):
        """Exercise the real CUDA timing calculation and telemetry parser offline."""
        torch = mock.Mock()
        torch.cuda.device_count.return_value = 1
        torch.cuda.Event.return_value.elapsed_time.return_value = 220
        monitor = mock.Mock()
        monitor.poll.return_value = None
        row = '2460,100,449.5,68,Not Active,Not Active,Not Active\n'
        monitor.communicate.return_value = (row * 40, None)
        with (mock.patch.dict(sys.modules, torch=torch),
              mock.patch.object(compute_probe.subprocess, 'Popen') as popen,
              mock.patch.object(compute_probe.time, 'monotonic', side_effect=[0, 0, 5, 5, 5, 5, 25, 25])):
            popen.return_value.__enter__.return_value = monitor
            probe = compute_probe.measure(warmup=5, duration=20, interval_ms=500)
        monitor.terminate.assert_called_once()
        self.assertEqual(torch.mm.call_count, 64)
        self.assertAlmostEqual(probe['bf16_tflops']['median'], 159.93, places=2)
        self.assertTrue(hardware_gate.evaluate_compute(probe=probe)['passed'])
        self.assertTrue(compute_probe.telemetry(row + row.replace('Not Active', 'Active'))['thermal_slowdown'])
        with self.assertRaises(ValueError):
            compute_probe.telemetry(row.replace('Not Active', 'N/A'))

    def test_compute_report_saved_and_invalid_ssh_evidence_blocks(self):
        journal = mock.Mock()
        run = dict(instance_id=42, known_hosts='hosts', host='host', port=22)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            journal.run.return_value = mock.Mock(returncode=0, stdout=json.dumps(self.probe))
            report = provision.compute_gate(journal=journal, run=run, directory=directory)
            self.assertTrue(report['passed'])
            self.assertEqual(json.loads((directory / 'compute-42.json').read_text()), report)
            args = journal.run.call_args.kwargs
            self.assertEqual(args['input_text'], (SCRIPTS / 'compute_probe.py').read_text())
            self.assertIn('--warmup 5 --duration 20 --interval-ms 500', args['args'][-1])
            for code, stdout in [(255, json.dumps(self.probe)), (0, 'invalid'), (0, '{}')]:
                journal.run.return_value = mock.Mock(returncode=code, stdout=stdout)
                with self.assertRaises(Blocked):
                    provision.compute_gate(journal=journal, run=run, directory=directory)

    def test_locked_gpu_rejected_before_network_and_next_offer_requested(self):
        """Use the real provisioning loop without renting a machine or contacting S3."""
        self.probe['clock_mhz'] = dict.fromkeys(self.probe['clock_mhz'], 1200)
        offer = dict(id=7, machine_id=11, dph_total=0.5)
        record = dict(id=42)
        journal = mock.Mock()
        hardware = dict(gpus=[dict(pcie_h2d_gbps=25)], physical_cores=32, memory_bytes=128e9)
        journal.run.side_effect = [mock.Mock(returncode=0),
                                   mock.Mock(returncode=0, stdout=json.dumps(hardware)),
                                   mock.Mock(returncode=0, stdout=json.dumps(self.probe))]
        with (tempfile.TemporaryDirectory() as tmp,
              mock.patch.object(provision, 'REPO', Path(tmp)),
              mock.patch.multiple(provision, **{key: mock.DEFAULT for key in (
                  'search_offers', 'git_preflight', 'instances', '_read_receipt', '_wait_for_created_instance',
                  'wait_for_start', '_actual_price', 'select_endpoint', 'evaluate', 'reject', 'network_gate')}) as f):
            f['search_offers'].side_effect = [[offer], Blocked('next search')]
            f['instances'].return_value = []
            f['_read_receipt'].return_value = dict(outcome='created', instance_id=42, offer_id=7)
            f['_wait_for_created_instance'].return_value = record
            f['wait_for_start'].return_value = dict(record=record)
            f['_actual_price'].return_value = 0.5
            f['select_endpoint'].return_value = dict(host='host', port=22)
            f['evaluate'].return_value = dict(passed=True)
            with self.assertRaisesRegex(Blocked, 'next search'):
                provision.provision(journal=journal, state={}, directory=Path(tmp), commit='a' * 40,
                                    save=mock.Mock(), branch='main')
            f['network_gate'].assert_not_called()
            f['reject'].assert_called_once()
            self.assertEqual(f['reject'].call_args.kwargs['cooldown'], 'hardware')
            self.assertIn('clock_mhz', f['reject'].call_args.kwargs['reason'])
            self.assertEqual(f['search_offers'].call_args.kwargs['excluded'], {11})

    def test_healthy_gpu_passes_despite_brief_dips(self):
        report = hardware_gate.evaluate_compute(probe=self.probe)
        self.assertTrue(report['passed'], report['failures'])
        self.assertEqual(report['failures'], [])
        self.assertEqual(report['probe'], self.probe)

    def test_locked_clock_fails_even_at_full_utilization(self):
        self.probe['clock_mhz'] = dict.fromkeys(self.probe['clock_mhz'], 1200)
        self.probe['utilization_pct'] = dict.fromkeys(self.probe['utilization_pct'], 100)
        report = hardware_gate.evaluate_compute(probe=self.probe)
        self.assertFalse(report['passed'])
        self.assertIn('clock', ' '.join(report['failures']).lower())
        self.assertEqual(report['probe'], self.probe)

    def test_inclusive_limits_use_medians_and_peak_temperature(self):
        self.probe.update(duration_seconds=20, samples=35)
        for key, limit in [('clock_mhz', 2200), ('utilization_pct', 95), ('bf16_tflops', 120)]:
            self.probe[key].update(median=limit, mean=limit - 1)
        self.probe['temperature_c']['max'] = 85
        report = hardware_gate.evaluate_compute(probe=self.probe)
        self.assertTrue(report['passed'], report['failures'])

    def test_each_compute_limit_is_required(self):
        for key, stat, value in [('clock_mhz', 'median', 2199), ('utilization_pct', 'median', 94.9),
                                 ('bf16_tflops', 'median', 119.9), ('temperature_c', 'max', 85.1),
                                 ('thermal_slowdown', None, True), ('power_brake_slowdown', None, True)]:
            with self.subTest(key=key):
                measurement = value if stat is None else {**self.probe[key], stat: value}
                if stat == 'median':
                    measurement['mean'] = value + 1
                report = hardware_gate.evaluate_compute(probe={**self.probe, key: measurement})
                self.assertFalse(report['passed'])
                self.assertTrue(report['failures'])
                self.assertNotIn('Incomplete or malformed', ' '.join(report['failures']))

    def assert_malformed(self, probe):
        """Distinguish invalid telemetry from a measured performance failure."""
        report = hardware_gate.evaluate_compute(probe=probe)
        self.assertFalse(report['passed'])
        self.assertIn('Incomplete or malformed', ' '.join(report['failures']))

    def test_all_measurements_and_summary_statistics_are_required(self):
        for key, value in self.probe.items():
            with self.subTest(key=key):
                incomplete = self.probe.copy()
                del incomplete[key]
                self.assert_malformed(incomplete)
            if isinstance(value, dict):
                for stat in value:
                    with self.subTest(key=key, stat=stat):
                        incomplete = value.copy()
                        del incomplete[stat]
                        self.assert_malformed({**self.probe, key: incomplete})

    def test_malformed_measurements_fail_closed(self):
        for key, value in [('warmup_seconds', 4.99), ('duration_seconds', 19.99),
                           ('samples', 34), ('batches', 0),
                           ('warmup_seconds', '5'), ('duration_seconds', float('inf')),
                           ('samples', 40.5), ('batches', True), ('thermal_slowdown', 0),
                           ('power_brake_slowdown', 'Not Active'), ('clock_mhz', 2550),
                           ('power_watts', {**self.probe['power_watts'], 'mean': float('nan')}),
                           ('bf16_tflops', {**self.probe['bf16_tflops'], 'min': False})]:
            with self.subTest(key=key, value=value):
                self.assert_malformed({**self.probe, key: value})


class NetworkTest(unittest.TestCase):
    def test_only_2xx_puts_count_for_both_gates(self):
        with tempfile.TemporaryDirectory() as temp:
            # Isolate both the temporary payload and curl; never contact S3.
            script = (SCRIPTS / 'network-gate.sh').read_text().replace('/tmp/.netgate-test.bin', 'payload')
            curl = Path(temp) / 'curl'
            curl.write_text('''#!/bin/bash
[[ $1 == -q && "$*" == *'%{http_code}'* ]] || exit 1
case "$*" in
  *DELETE*) printf '204 ' ;;
  *speed_upload*) echo "$UPLOAD_STATUS 4096000" ;;
  *) echo "$LATENCY_STATUS 0.01 0.02 0.03 0.04" ;;
esac
''')
            curl.chmod(0o700)
            env = dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}', S3_PRESIGNED_PUT='put',
                       S3_PRESIGNED_DELETE='delete', NETWORK_GATE_UPLOAD_SIZE_MB='1')
            for stage in ('UPLOAD', 'LATENCY'):
                for setting in ('MAX_ATTEMPTS', 'SAMPLES'):
                    env[f'NETWORK_GATE_{stage}_{setting}'] = '1'
            for latency, upload, code in [('200', '201', 0), ('301', '200', 1), ('200', '307', 1)]:
                with self.subTest(latency=latency, upload=upload):
                    env.update(LATENCY_STATUS=latency, UPLOAD_STATUS=upload)
                    result = subprocess.run(['bash'], input=script, cwd=temp, env=env, text=True,
                                            capture_output=True, timeout=10)
                    self.assertEqual(result.returncode, code, result.stdout + result.stderr)
