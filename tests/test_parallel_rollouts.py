"""Exercise the spawned rollout protocol without LIBERO, a checkpoint or CUDA."""

from contextlib import contextmanager
import multiprocessing as mp
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nano_pi0.benchmarking import inference, parallel


_SETTINGS = {"execute_action_steps": 10, "max_env_steps": 300}


def _job(index):
    return {"task": "fake", "episode": str(index), "demo_file": "fake.h5", "repeat": 0,
            "env_seed": 100 + index, "policy_seed": 200 + index}


class _Environment:
    action_dim = 1

    def __init__(self, index):
        self.index = index
        self.steps = 0
        self.success_step = [301, 1, 11, 10, 300][index]

    def observation(self):
        image = np.full((2, 2, 3), self.index, dtype=np.uint8)
        return {"robot0_gripper_qpos": np.array([self.steps, self.index]),
                "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.zeros(4),
                "agentview_image": image, "robot0_eye_in_hand_image": image + 1}

    def step(self, action):
        if action[0] != self.steps:
            raise AssertionError("Expected a fresh ten-action prefix")
        self.steps += 1
        return self.observation(), 0, True, {}

    def _check_success(self):
        return self.steps == self.success_step


@contextmanager
def _episode(*, demo_file, episode_name):
    """Check that every restoration, including slot reuse, resets both simulator RNGs."""
    index = int(episode_name)
    if index < 0:
        raise ValueError("bad demo")
    seed = _job(index)["env_seed"]
    if random.random() != random.Random(seed).random() or np.random.rand() != np.random.RandomState(seed).rand():
        raise AssertionError("Wrong simulator seed")
    env = _Environment(index)
    yield env, episode_name, env.observation()


def _fake_worker(connection):
    """Install the fake inside the spawned interpreter, leaving the real IPC loop intact."""
    with patch.object(parallel, "open_episode", _episode):
        parallel._worker(connection)


class ParallelRolloutsTest(unittest.TestCase):
    def test_rounds_and_random_streams(self):
        jobs = [_job(i) for i in range(5)]
        for batch_size in (1, 4):
            expected = [torch.Generator().manual_seed(job["policy_seed"]) for job in jobs]
            batches = []

            def predict(*, policy, instructions, robot_states, cam_obs, generators):
                batches.append(len(instructions))
                for row, name in enumerate(instructions):
                    index = int(name)
                    self.assertEqual(robot_states[row, 1], index)
                    self.assertEqual(cam_obs[0][row, 0, 0, 0], index)
                    self.assertEqual(cam_obs[1][row, 0, 0, 0], index + 1)
                    self.assertEqual(torch.rand((), generator=generators[row]),
                                     torch.rand((), generator=expected[index]))
                actions = robot_states[:, :1] + torch.arange(50)
                actions[:, 10:] = -1
                return actions.unsqueeze(-1)

            with patch.object(parallel, "_worker", _fake_worker), patch.object(inference, "predict_batch", predict):
                results = parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=jobs,
                                                     settings=_SETTINGS, width=4, batch_size=batch_size)
            self.assertEqual(max(batches), batch_size)
            self.assertEqual(sum(batches), 64)
            self.assertEqual(results, [
                {**job, "success": i != 0, "steps": steps, "exit_reason": "success" if i else "step_limit"}
                for i, (job, steps) in enumerate(zip(jobs, [300, 1, 11, 10, 300], strict=True))
            ])

    def test_worker_error_and_timeout_reap_children(self):
        before = set(mp.active_children())
        for timeout, error, message in [(60, RuntimeError, "bad demo"), (0, TimeoutError, "timed out")]:
            with patch.object(parallel, "_worker", _fake_worker), patch.object(parallel, "_TIMEOUT_SECONDS", timeout):
                with self.assertRaisesRegex(error, message):
                    parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=[_job(-1)],
                                               settings=_SETTINGS, width=4, batch_size=1)
            self.assertFalse(set(mp.active_children()) - before)
