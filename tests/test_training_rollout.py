"""Test rollout aggregation without loading LIBERO or a pretrained model."""

from contextlib import nullcontext
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nano_pi0.normalizer import Normalizer
from nano_pi0.training.rollout import evaluate_rollouts


class RolloutTests(unittest.TestCase):
    def test_fixed_trials_and_isolated_randomness(self):
        """Repeat validation states, not frames, without advancing training RNGs."""
        model = torch.nn.Identity()
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("pick", "train"), ("pick", "a"), ("pick", "a"), ("pick", "b")],
                task_files={"pick": "pick_demo.hdf5"},
            ),
            indices=[1, 2, 3],
        )
        normalizer = Normalizer(
            actions_mean=torch.zeros(7), actions_std=torch.ones(7),
            robot_states_mean=torch.zeros(9), robot_states_std=torch.ones(9),
        )
        trials = []

        def run_episode(*, env, **kwargs):
            self.assertFalse(model.training)
            trials.append((env, random.random(), np.random.rand(), torch.rand(()).item()))
            return (True, 3, "success") if env == "a" else (False, 9, "step_limit")

        def open_episode(*, demo_file, episode_name):
            """Verify validation trials use the task that owns the held-out episodes."""
            self.assertEqual(demo_file, "pick_demo.hdf5")
            return nullcontext((episode_name, "task", {}))

        simulator = SimpleNamespace(open_episode=open_episode, run_episode=run_episode)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        with patch.dict("sys.modules", {"nano_pi0.rollout": simulator}):
            for _ in range(2):
                metrics = evaluate_rollouts(
                    model=model,
                    normalizer=normalizer,
                    device="cpu",
                    subset=subset,
                    settings=dict(num_episodes=3, seed=7, execute_action_steps=1, max_env_steps=9),
                )
        self.assertEqual(metrics["success_rate"], 2 / 3)
        self.assertEqual(metrics["mean_episode_length"], 5)
        self.assertEqual(metrics["mean_steps_to_success"], 3)
        self.assertEqual([t[0] for t in trials[:3]], ["a", "b", "a"])
        self.assertNotEqual(trials[0], trials[2])
        self.assertEqual(trials[:3], trials[3:])
        self.assertTrue(model.training)
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_tasks_open_their_own_demo_file(self):
        """Repeated demo names must resolve to the HDF5 file of their own task."""
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("first", "demo_0"), ("second", "demo_0")],
                task_files={"first": "first_demo.hdf5", "second": "second_demo.hdf5"},
            ),
            indices=[0, 1],
        )
        normalizer = Normalizer(
            actions_mean=torch.zeros(7), actions_std=torch.ones(7),
            robot_states_mean=torch.zeros(9), robot_states_std=torch.ones(9),
        )
        opened = []

        def open_episode(*, demo_file, episode_name):
            opened.append((demo_file, episode_name))
            return nullcontext((demo_file, "task", {}))

        def run_episode(*, env, **kwargs):
            return (True, 1, "success")

        simulator = SimpleNamespace(open_episode=open_episode, run_episode=run_episode)
        with patch.dict("sys.modules", {"nano_pi0.rollout": simulator}):
            evaluate_rollouts(
                model=torch.nn.Identity(),
                normalizer=normalizer,
                device="cpu",
                subset=subset,
                settings=dict(num_episodes=4, seed=0, execute_action_steps=1, max_env_steps=1),
            )
        self.assertEqual(
            opened,
            [("first_demo.hdf5", "demo_0"), ("second_demo.hdf5", "demo_0")] * 2,
        )
