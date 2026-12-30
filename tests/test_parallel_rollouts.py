"""Exercise the spawned rollout protocol without LIBERO, a checkpoint or CUDA."""

from contextlib import contextmanager, nullcontext
import json
import multiprocessing as mp
import random
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from nano_pi0 import batch_inference, rollout_parallel


_SETTINGS = {"execute_action_steps": 10, "max_env_steps": 300, "num_action_steps": 10}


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


def _fake_worker(connection, settings):
    """Install the fake inside the spawned interpreter, leaving the real IPC loop intact."""
    with patch.object(rollout_parallel, "open_episode", _episode):
        rollout_parallel._worker(connection, settings)


class ParallelRolloutsTest(unittest.TestCase):
    def test_rounds_and_random_streams(self):
        jobs = [_job(i) for i in range(5)]
        for batch_size in (1, 4):
            expected = [torch.Generator().manual_seed(job["policy_seed"]) for job in jobs]
            batches = []

            def predict(*, policy, instructions, robot_states, cam_obs, generators,
                        num_action_steps):
                self.assertEqual(num_action_steps, 10)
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

            with patch.object(rollout_parallel, "_worker", _fake_worker), patch.object(batch_inference, "predict_batch", predict):
                results = rollout_parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=jobs,
                                                     settings=_SETTINGS, width=4, batch_size=batch_size)
            self.assertEqual(max(batches), batch_size)
            self.assertEqual(sum(batches), 64)
            self.assertEqual(results, [
                {**job, "success": i != 0, "steps": steps, "exit_reason": "success" if i else "step_limit"}
                for i, (job, steps) in enumerate(zip(jobs, [300, 1, 11, 10, 300], strict=True))
            ])

    def test_widths_and_first_actions(self):
        """Exercise full pools and slot reuse without starting sixteen simulators."""
        for width in (1, 2, 4, 8, 16):
            for batch_size in sorted({1, width}):
                with self.subTest(width=width, batch_size=batch_size):
                    jobs = [_job(i) for i in range(width + 1)]
                    slots = [Mock() for _ in range(width)]
                    for i, slot in enumerate(slots):
                        # Give the first slot a second trial after two rounds.
                        replies = [("inputs", i), ("inputs", -1), ("done", (True, 11, "success"))]
                        if i == 0:
                            replies.extend([("inputs", width), ("done", (True, 1, "success"))])
                        slot.recv.side_effect = replies

                    def predict(*, policy, batch, action_steps, num_action_steps):
                        self.assertEqual(num_action_steps, 10)
                        return np.array([np.full((action_steps, 2), i, dtype=np.float32) for i, _ in batch])

                    with (
                        patch.object(rollout_parallel, "_workers", return_value=nullcontext(slots)) as workers,
                        patch.object(rollout_parallel, "_predict", side_effect=predict) as predictions,
                    ):
                        results = rollout_parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=jobs,
                                                                      settings=_SETTINGS, width=width,
                                                             batch_size=batch_size, capture_first=True)
                    workers.assert_called_once_with(width, _SETTINGS)
                    sizes = [len(call.kwargs["batch"]) for call in predictions.call_args_list]
                    self.assertEqual(sizes, [batch_size] * (2 * width // batch_size) + [1])
                    for i, record in enumerate(json.loads(json.dumps(results))):
                        self.assertEqual(record["first_actions"], [[float(i), float(i)]] * 10)
                        self.assertNotIn("first_actions", jobs[i])

    def test_worker_honors_configured_step_limits(self):
        """Stop mid-prefix at max_env_steps instead of executing extra actions."""
        env = _Environment(0)
        settings = {"execute_action_steps": 3, "max_env_steps": 5, "num_action_steps": 10}

        class Connection:
            def send(self, message):
                pass

            def recv(self):
                return np.array([[env.steps + k] for k in range(3)], dtype=np.float32)

        @contextmanager
        def episode(*, demo_file, episode_name):
            yield env, episode_name, env.observation()

        with patch.object(rollout_parallel, "open_episode", episode):
            result = rollout_parallel._run_trial(
                connection=Connection(), job=_job(0), settings=settings)
        self.assertEqual(env.steps, 5)
        self.assertEqual(result, (False, 5, "step_limit"))

    def test_invalid_pool_sizes(self):
        for width, batch_size in [(0, 1), (1, 2), (4, 0), (4, 5), (2.5, 1)]:
            with self.assertRaisesRegex(ValueError, "width"):
                rollout_parallel.evaluate_parallel(policy={}, jobs=[], settings=_SETTINGS,
                                               width=width, batch_size=batch_size)

    def test_worker_error_and_timeout_reap_children(self):
        before = set(mp.active_children())
        for timeout, error, message in [(60, RuntimeError, "bad demo"), (0, TimeoutError, "timed out")]:
            with patch.object(rollout_parallel, "_worker", _fake_worker), patch.object(rollout_parallel, "_TIMEOUT_SECONDS", timeout):
                with self.assertRaisesRegex(error, message):
                    rollout_parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=[_job(-1)],
                                                   settings=_SETTINGS, width=4, batch_size=1)
            self.assertFalse(set(mp.active_children()) - before)
