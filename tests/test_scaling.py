"""Offline checks for randomized rollout scaling measurements and comparisons."""

from contextlib import contextmanager
import json
import random
import unittest
from unittest.mock import patch

from nano_pi0 import rollout
from nano_pi0.benchmarking import scaling


def _jobs():
    return [
        {
            "task": f"task_{index // 10}",
            "demo_file": f"task_{index // 10}_demo.hdf5",
            "episode": f"demo_{index % 10}",
            "env_seed": 100 + index,
            "policy_seed": 200 + index,
            "repeat": 0,
        }
        for index in range(40)
    ]


def _config():
    return {
        "rollout": {
            "enabled": True,
            "num_evaluations": 20,
            "reuse_vlm": False,
            "trials_per_task": 10,
            "max_env_steps": 300,
            "execute_action_steps": 20,
            "num_action_steps": 10,
            "seed": 42,
        }
    }


def _prefix(index, *, offset=0.0):
    return [
        [
            offset + index * 0.01 + row * 0.001 + column * 0.0001
            for column in range(7)
        ]
        for row in range(20)
    ]


def _trial_id(job):
    return f"{job['task']}/{job['episode']}/repeat={job['repeat']}"


def _clock_times(durations):
    rng = random.Random(scaling.BLOCK_ORDER_SEED)
    times = [0.0, 0.25]
    current = 1.0
    for block in range(2):
        order = list(scaling.CASE_WIDTHS)
        rng.shuffle(order)
        for width in order:
            times.extend([current, current + durations[block][width]])
            current += 20.0
    return times


@contextmanager
def _resources():
    yield [{
        "cpu_percent": {"cpu0": 20.0},
        "ram_used_mib": 512.0,
        "ram_total_mib": 4096.0,
        "gpus": [{
            "index": 0,
            "utilization_percent": 40,
            "memory_used_mib": 1024,
            "memory_total_mib": 8192,
        }],
    }]


class ScalingTests(unittest.TestCase):
    def _run(self, *, durations, sequential_fake, parallel_fake):
        calls = []

        def record(label, payload):
            # Every milestone must be JSON serializable.
            json.loads(json.dumps(payload, allow_nan=False))
            calls.append((label, payload))

        with (
            patch.object(
                scaling,
                "load_workload",
                return_value=(_config(), {"device": "cpu"}, _jobs()),
            ) as load,
            patch.object(scaling, "sequential", side_effect=sequential_fake) as seq,
            patch.object(scaling, "evaluate_parallel", side_effect=parallel_fake) as par,
            patch.object(scaling, "sample_resources", side_effect=_resources),
            patch.object(scaling, "perf_counter", side_effect=iter(_clock_times(durations))),
        ):
            result = scaling.run_scaling(checkpoint="candidate.pt", record=record)
        return result, calls, load, seq, par

    def test_two_blocks_full_workload_zero_successes_and_selection(self):
        jobs = _jobs()
        sequence_calls = []
        full_sequential = [0]
        parallel_calls = {}
        durations = [
            {1: 4.0, 2: 3.0, 4: 1.0, 8: 2.0, 16: 5.0},
            {1: 4.4, 2: 2.5, 4: 1.2, 8: 2.2, 16: 5.5},
        ]

        def fake_sequential(*, policy, jobs, settings):
            sequence_calls.append((policy, len(jobs), settings["max_env_steps"]))
            if settings["max_env_steps"] == 10:
                return [{**jobs[0], "success": False, "steps": 10,
                         "exit_reason": "step_limit", "first_actions": _prefix(0)}]
            block = full_sequential[0]
            full_sequential[0] += 1
            offset = 0.25 * block
            return [
                {
                    **job,
                    "success": False,
                    "steps": 300,
                    "exit_reason": "step_limit",
                    "first_actions": _prefix(index, offset=offset),
                }
                for index, job in enumerate(jobs)
            ]

        def fake_parallel(*, policy, jobs, settings, width, batch_size, capture_first=False):
            self.assertTrue(capture_first)
            self.assertEqual(batch_size, width)
            block = parallel_calls.get(width, 0)
            parallel_calls[width] = block + 1
            offset = 0.5 + 0.25 * block
            return [
                {
                    **job,
                    "success": False,
                    "steps": 300,
                    "exit_reason": "step_limit",
                    "first_actions": _prefix(index, offset=offset),
                }
                for index, job in enumerate(jobs)
            ]

        result, recorded, load, seq, par = self._run(
            durations=durations,
            sequential_fake=fake_sequential,
            parallel_fake=fake_parallel,
        )

        load.assert_called_once_with(checkpoint="candidate.pt")
        # One ten-step warmup, then one full sequential reference in each block.
        self.assertEqual(
            [(workload_trials, max_steps) for _, workload_trials, max_steps in sequence_calls],
            [(1, 10), (40, 300), (40, 300)],
        )
        for width in scaling.PARALLEL_WIDTHS:
            self.assertEqual(parallel_calls[width], 2)
        self.assertEqual(
            sorted(call.kwargs["width"] for call in par.call_args_list),
            sorted(list(scaling.PARALLEL_WIDTHS) * 2),
        )

        self.assertEqual(result["selected_width"], 4)
        self.assertTrue(result["provisional"])
        self.assertEqual(result["status"], "provisional")
        self.assertTrue(result["selection"]["provisional"])
        self.assertEqual(result["selection"]["complete_widths"], [1, 2, 4, 8, 16])
        self.assertEqual(result["selection"]["incomplete_widths"], [])
        self.assertEqual(result["trial_count"], 40)
        self.assertEqual(result["warmup"]["steps"], 10)

        blocks = result["blocks"]
        self.assertEqual(len(blocks), 2)
        for block in blocks:
            self.assertEqual(sorted(block["order"]), [1, 2, 4, 8, 16])
            self.assertEqual(len(block["cases"]), 5)
        self.assertEqual(len(result["cases"]), 10)
        for case in result["cases"]:
            self.assertEqual(case["status"], "complete")
            self.assertEqual(len(case["trials"]), 40)
            self.assertEqual(case["successes"], 0)
            self.assertTrue(case["zero_successes"])
            self.assertEqual(case["resources"]["peak_gpu_memory_mib"], 1024.0)
            self.assertEqual(case["resources"]["mean_gpu_utilization_percent"], 40.0)
            self.assertEqual(case["resources"]["peak_ram_used_mib"], 512.0)
            self.assertEqual(len(case["samples"]), 1)
        self.assertTrue(result["zero_successes"])
        self.assertTrue(result["zero_successes_detail"]["all_complete_cases_zero"])
        self.assertTrue(any("zero successes" in note for note in result["notes"]))

        for case in result["cases"]:
            if case["width"] == 1:
                continue
            comparison = case["comparison"]
            self.assertEqual(comparison["paired_count"], 40)
            self.assertEqual(comparison["first_action_compared_trials"], 40)
            self.assertAlmostEqual(comparison["first_action_max_abs_delta"], 0.5)
            self.assertAlmostEqual(comparison["first_action_mean_abs_delta"], 0.5)
            self.assertEqual(comparison["success_disagreement_ids"], [])
            self.assertEqual(comparison["termination_step_changes"], [])

        drift = result["sequential_repeat_drift"]
        self.assertTrue(drift["available"])
        self.assertEqual(drift["paired_count"], 40)
        self.assertAlmostEqual(drift["first_action_max_abs_delta"], 0.25)
        self.assertAlmostEqual(drift["first_action_mean_abs_delta"], 0.25)
        self.assertAlmostEqual(drift["elapsed_s"]["delta_s"], 0.4)
        self.assertAlmostEqual(drift["elapsed_s"]["percent_change"], 10.0)

        labels = [label for label, _ in recorded]
        for expected in ("warmup_complete", "case_complete", "selection", "complete"):
            self.assertIn(expected, labels)
        json.loads(json.dumps(result, allow_nan=False))

    def test_disagreements_and_termination_drift_are_reported(self):
        jobs = _jobs()
        full_sequential = [0]
        parallel_calls = {}
        durations = [
            {1: 4.0, 2: 3.0, 4: 1.0, 8: 2.0, 16: 5.0},
            {1: 4.0, 2: 3.0, 4: 1.0, 8: 2.0, 16: 5.0},
        ]

        def fake_sequential(*, policy, jobs, settings):
            if settings["max_env_steps"] == 10:
                return []
            block = full_sequential[0]
            full_sequential[0] += 1
            return [
                {
                    **job,
                    "success": False,
                    "steps": 300,
                    "exit_reason": "step_limit",
                    "first_actions": _prefix(index),
                }
                for index, job in enumerate(jobs)
            ]

        def fake_parallel(*, policy, jobs, settings, width, batch_size, capture_first=False):
            block = parallel_calls.get(width, 0)
            parallel_calls[width] = block + 1
            results = []
            for index, job in enumerate(jobs):
                success = False
                steps = 300
                if width == 4 and block == 0 and index == 1:
                    success = True
                    steps = 123
                elif width == 4 and block == 0 and index == 2:
                    steps = 299
                results.append({
                    **job,
                    "success": success,
                    "steps": steps,
                    "exit_reason": "success" if success else "step_limit",
                    "first_actions": _prefix(index, offset=0.5),
                })
            return results

        result, _, _, _, _ = self._run(
            durations=durations,
            sequential_fake=fake_sequential,
            parallel_fake=fake_parallel,
        )

        width4_block0 = next(
            case for case in result["cases"]
            if case["width"] == 4 and case["block"] == 0
        )
        comparison = width4_block0["comparison"]
        first_id = _trial_id(jobs[1])
        second_id = _trial_id(jobs[2])
        self.assertEqual(comparison["success_counts"], {"reference": 0, "candidate": 1})
        self.assertEqual(comparison["success_disagreement_ids"], [first_id])
        self.assertEqual(comparison["success_disagreements"][0]["candidate"], True)
        self.assertEqual(comparison["termination_step_changed_count"], 2)
        self.assertEqual(
            [change["id"] for change in comparison["termination_step_changes"]],
            [first_id, second_id],
        )
        self.assertEqual(
            [change["delta"] for change in comparison["termination_step_changes"]],
            [-177, -1],
        )
        self.assertEqual(comparison["termination_step_max_abs_delta"], 177)
        self.assertFalse(result["zero_successes"])
        self.assertTrue(width4_block0["zero_successes"] is False)
        self.assertTrue(result["provisional"])
        # Selection remains timing-only and provisional despite the disagreement.
        self.assertEqual(result["selected_width"], 4)

    def test_worker_error_does_not_skip_remaining_widths(self):
        jobs = _jobs()
        full_sequential = [0]
        attempted = {}
        durations = [
            {1: 4.0, 2: 3.0, 4: 1.0, 8: 2.0, 16: 5.0},
            {1: 4.0, 2: 3.0, 4: 1.0, 8: 2.0, 16: 5.0},
        ]

        def fake_sequential(*, policy, jobs, settings):
            if settings["max_env_steps"] == 10:
                return []
            full_sequential[0] += 1
            return [
                {
                    **job,
                    "success": False,
                    "steps": 300,
                    "exit_reason": "step_limit",
                    "first_actions": _prefix(index),
                }
                for index, job in enumerate(jobs)
            ]

        def fake_parallel(*, policy, jobs, settings, width, batch_size, capture_first=False):
            attempted[width] = attempted.get(width, 0) + 1
            if width == 16:
                raise RuntimeError("worker failed to start")
            return [
                {
                    **job,
                    "success": False,
                    "steps": 300,
                    "exit_reason": "step_limit",
                    "first_actions": _prefix(index, offset=0.5),
                }
                for index, job in enumerate(jobs)
            ]

        result, recorded, _, _, _ = self._run(
            durations=durations,
            sequential_fake=fake_sequential,
            parallel_fake=fake_parallel,
        )

        for width in scaling.PARALLEL_WIDTHS:
            self.assertEqual(attempted[width], 2)
        self.assertEqual(result["selected_width"], 4)
        self.assertEqual(result["selection"]["incomplete_widths"], [16])
        errors = [case for case in result["cases"] if case["width"] == 16]
        self.assertEqual(len(errors), 2)
        for case in errors:
            self.assertEqual(case["status"], "error")
            self.assertFalse(case["complete"])
            self.assertIn("worker failed to start", case["error"])
            self.assertIsNone(case["comparison"])
        for case in result["cases"]:
            if case["width"] in (2, 4, 8):
                self.assertEqual(case["status"], "complete")
                self.assertIsNotNone(case["comparison"])
                self.assertEqual(case["comparison"]["paired_count"], 40)
        self.assertEqual(
            sum(label == "case_error" for label, _ in recorded),
            2,
        )
        # The second block still ran and compared its remaining widths.
        self.assertEqual(sum(block["block"] for block in result["blocks"]), 1)
        json.loads(json.dumps(result, allow_nan=False))

    def test_sequential_instrumentation_captures_first_prefixes_and_restores(self):
        jobs = _jobs()
        prefix_calls = [0]

        def fake_predict(*, policy, marker, **kwargs):
            value = policy["index"]
            if marker == "first":
                prefix_calls[0] += 1
            else:
                value += 100
            row = [[value + r * 0.01 + c * 0.001 for c in range(7)] for r in range(20)]
            return [[[*column] for column in row] for _ in range(1)]

        def fake_run_episode(*, env, **kwargs):
            rollout.predict_action_chunk(policy={"index": env}, marker="first", num_action_steps=10)
            rollout.predict_action_chunk(policy={"index": env}, marker="second", num_action_steps=10)
            return False, 300, "step_limit"

        original_predict = rollout.predict_action_chunk
        original_run = rollout.run_episode

        def fake_sequential(*, policy, jobs, settings):
            results = []
            for index, job in enumerate(jobs):
                success, steps, reason = rollout.run_episode(
                    env=index,
                    instruction="fake",
                    obs={},
                    policy=policy,
                    num_action_steps=settings["num_action_steps"],
                )
                results.append({
                    **job,
                    "success": success,
                    "steps": steps,
                    "exit_reason": reason,
                })
            return results

        try:
            with (
                patch.object(rollout, "predict_action_chunk", fake_predict),
                patch.object(rollout, "run_episode", fake_run_episode),
                patch.object(scaling, "sequential", fake_sequential),
            ):
                results, prefixes = scaling._run_sequential(
                    policy={"device": "cpu"},
                    jobs=jobs,
                    settings=_config()["rollout"],
                )
                self.assertEqual(prefix_calls[0], 40)
                self.assertIsNotNone(prefixes)
                self.assertEqual(len(prefixes), 40)
                for index, prefix in enumerate(prefixes):
                    self.assertEqual(prefix[0][0], float(index))
                self.assertEqual(len(results), 40)
                self.assertIs(rollout.predict_action_chunk, fake_predict)
                self.assertIs(rollout.run_episode, fake_run_episode)
        finally:
            self.assertIsNot(original_predict, fake_predict)
            self.assertIsNot(original_run, fake_run_episode)


if __name__ == "__main__":
    unittest.main()
