"""Offline tests of benchmark monitoring with synthetic Linux and NVIDIA data."""

import json
import subprocess
from threading import current_thread
import unittest
from unittest import mock

from nano_pi0.benchmarking import resources


class ResourceTests(unittest.TestCase):
    def test_short_run_collects_json_sample_and_joins_worker(self):
        before = 'cpu 100 0 0 0 0\ncpu0 10 0 0 20 0 0 0 0 1 0\ncpu2 1 0 0 2 0\n'
        after = 'cpu0 12 0 0 25 1 1 1 0 3 0\ncpu2 1 0 0 2 0\ncpu3 2 0 0 0 0\nintr 50\n'
        memory = 'MemTotal: 8192 kB\nMemFree: 512 kB\nMemAvailable: 2048 kB\n'
        worker = []

        def query(command, *, text, timeout):
            worker.append(current_thread())
            self.assertEqual(command[0], 'nvidia-smi')
            self.assertTrue(text)
            self.assertGreater(timeout, 0)
            return '0, 96, 2048, 8192\n2, 3, 128, 4096\n'

        with (
            mock.patch.object(resources.Path, 'read_text', side_effect=[before, after, memory]),
            mock.patch.object(resources.subprocess, 'check_output', side_effect=query),
            mock.patch.object(resources.time, 'perf_counter', return_value=12.5),
            resources.sample_resources() as samples,
        ):
            self.assertIsInstance(samples, list)

        self.assertIsNot(worker[0], current_thread())
        self.assertFalse(worker[0].is_alive())
        self.assertEqual(json.loads(json.dumps(samples, allow_nan=False)), [{
            'time': 12.5,
            'cpu_percent': {'cpu0': 40.0, 'cpu2': None, 'cpu3': None},
            'ram_used_mib': 6,
            'ram_total_mib': 8,
            'gpus': [
                {'index': 0, 'utilization_percent': 96, 'memory_used_mib': 2048, 'memory_total_mib': 8192},
                {'index': 2, 'utilization_percent': 3, 'memory_used_mib': 128, 'memory_total_mib': 4096},
            ],
        }])

    def test_monitor_uses_adjacent_deltas_and_discounts_query_time(self):
        stop = mock.Mock()
        stop.wait.side_effect = [False, True]
        ticks = [{'cpu0': pair} for pair in [(10, 2), (20, 7), (30, 8)]]
        samples = []
        with (
            mock.patch.object(resources, '_cpu_ticks', side_effect=ticks),
            mock.patch.object(resources, '_ram_mib', return_value=(2, 8)),
            mock.patch.object(resources, '_gpus', return_value=[]),
            mock.patch.object(resources.time, 'perf_counter', side_effect=[5, 5.25, 6, 6.5]),
        ):
            resources._monitor(samples=samples, stop=stop)
        self.assertEqual([row['time'] for row in samples], [5, 6])
        self.assertEqual([row['cpu_percent']['cpu0'] for row in samples], [50, 90])
        self.assertEqual(stop.wait.call_args_list, [mock.call(0.75), mock.call(0.5)])

    def test_gpu_failures_reach_caller(self):
        with mock.patch.object(resources, '_cpu_ticks', return_value={'cpu0': (1, 0)}):
            for result in ['', '0, N/A, 1, 10', subprocess.TimeoutExpired('nvidia-smi', 5)]:
                expected = type(result) if isinstance(result, Exception) else ValueError
                with (
                    self.subTest(result=result),
                    mock.patch.object(resources.time, 'sleep'),
                    mock.patch.object(resources.subprocess, 'check_output', side_effect=[result] * 3),
                    self.assertRaises(expected),
                    resources.sample_resources(),
                ):
                    pass

    def test_body_failure_stops_worker_and_preserves_both_errors(self):
        def wait_until_stopped(*, samples, stop):
            if not stop.wait(2):
                raise AssertionError('monitor was not stopped')
            raise OSError('probe failed')

        with (
            mock.patch.object(resources, '_monitor', side_effect=wait_until_stopped),
            self.assertRaisesRegex(RuntimeError, 'benchmark failed') as caught,
            resources.sample_resources(),
        ):
            raise RuntimeError('benchmark failed')
        self.assertIn('probe failed', caught.exception.__notes__[0])
