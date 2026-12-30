"""Exercise state-index rollout dispatch without LIBERO or spawned workers."""

from contextlib import contextmanager
import random
import unittest
from unittest.mock import patch

import numpy as np

from nano_pi0 import rollout_parallel


class _Environment:
    action_dim = 1

    def __init__(self):
        self.steps = 0

    def observation(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        return {"robot0_gripper_qpos": np.array([self.steps, 0]),
                "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.zeros(4),
                "agentview_image": image, "robot0_eye_in_hand_image": image}

    def step(self, action):
        self.steps += 1
        return self.observation(), 0, True, {}

    def _check_success(self):
        return self.steps == 1


class _Connection:
    def __init__(self):
        self.sent = 0

    def send(self, message):
        self.sent += 1

    def recv(self):
        return np.zeros((1, 1), dtype=np.float32)


class StateIndexDispatchTests(unittest.TestCase):
    def test_state_index_jobs_use_benchmark_episode_opener(self):
        """Jobs with state_index restore fixed starts rather than named HDF5 demos."""
        job = {
            "task": "pick",
            "demo_file": "pick_demo.hdf5",
            "state_index": 2,
            "env_seed": 123,
            "policy_seed": 456,
        }
        opened = []

        @contextmanager
        def episode(*, demo_file, state_index):
            opened.append((demo_file, state_index))
            self.assertEqual(random.random(), random.Random(123).random())
            self.assertEqual(np.random.rand(), np.random.RandomState(123).rand())
            yield _Environment(), "task", _Environment().observation()

        def unexpected_episode(**kwargs):
            raise AssertionError("Demo-based opener must not serve state_index jobs")

        with (
            patch.object(rollout_parallel, "open_benchmark_episode", episode),
            patch.object(rollout_parallel, "open_episode", unexpected_episode),
        ):
            result = rollout_parallel._run_trial(
                connection=_Connection(),
                job=job,
                settings={"execute_action_steps": 1, "max_env_steps": 5, "num_action_steps": 2},
            )
        self.assertEqual(opened, [("pick_demo.hdf5", 2)])
        self.assertEqual(result, (True, 1, "success"))

    def test_diagnostic_names_state_index_trials(self):
        """Worker errors and timeouts identify state-index jobs without episode keys."""
        class ErrorConnection:
            def poll(self, timeout):
                return True

            def recv(self):
                return "error", "trace"

        class TimeoutConnection:
            def poll(self, timeout):
                return False

        job = {
            "task": "pick",
            "demo_file": "pick_demo.hdf5",
            "state_index": 2,
            "env_seed": 123,
            "policy_seed": 456,
        }
        with self.assertRaisesRegex(RuntimeError, "pick/state_index 2"):
            rollout_parallel._receive(connection=ErrorConnection(), job=job)
        with self.assertRaisesRegex(TimeoutError, "pick/state_index 2"):
            rollout_parallel._receive(connection=TimeoutConnection(), job=job)

    def test_demo_jobs_still_dispatch_to_open_episode(self):
        """Existing demo-based performance jobs keep their episode opener and label."""
        job = {
            "task": "pick",
            "demo_file": "pick_demo.hdf5",
            "episode": "demo_3",
            "repeat": 1,
            "env_seed": 12,
            "policy_seed": 34,
        }
        opened = []

        @contextmanager
        def episode(*, demo_file, episode_name):
            opened.append((demo_file, episode_name))
            yield _Environment(), "task", _Environment().observation()

        with (
            patch.object(
                rollout_parallel,
                "open_benchmark_episode",
                side_effect=AssertionError("Benchmark opener must not serve demo jobs"),
            ),
            patch.object(rollout_parallel, "open_episode", episode),
        ):
            result = rollout_parallel._run_trial(
                connection=_Connection(),
                job=job,
                settings={"execute_action_steps": 1, "max_env_steps": 5},
            )
        self.assertEqual(opened, [("pick_demo.hdf5", "demo_3")])
        self.assertEqual(result, (True, 1, "success"))


if __name__ == "__main__":
    unittest.main()
