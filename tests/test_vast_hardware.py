"""Offline tests for the remote Vast hardware and network gates."""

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

import create_request
import hardware_gate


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
