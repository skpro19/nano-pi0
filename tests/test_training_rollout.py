"""Test per-task rollout scheduling and aggregation without LIBERO."""

from contextlib import nullcontext
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nano_pi0.normalizer import Normalizer
from nano_pi0.training.rollout import evaluate_rollouts, summarize_rollouts


def make_normalizer():
    """Return an identity normalizer for policy dicts."""
    return Normalizer(
        actions_mean=torch.zeros(7), actions_std=torch.ones(7),
        robot_states_mean=torch.zeros(9), robot_states_std=torch.ones(9),
    )


class RolloutTests(unittest.TestCase):
    def test_trials_cycle_held_out_demos_per_task_with_stable_seeds(self):
        """Each task runs its own trials, reusing states and varying only noise."""
        model = torch.nn.Identity()
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("pick", "train"), ("pick", "a"), ("pick", "a"), ("pick", "b")],
                task_files={"pick": "pick_demo.hdf5"},
            ),
            indices=[1, 2, 3],
        )
        runs = []

        def run_episode(*, env, **kwargs):
            self.assertFalse(model.training)
            runs.append((env, random.random(), np.random.rand(), torch.rand(()).item()))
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
            trials = evaluate_rollouts(
                model=model,
                normalizer=make_normalizer(),
                device="cpu",
                subset=subset,
                settings=dict(trials_per_task=3, seed=7, execute_action_steps=1, max_env_steps=9),
            )
            repeated = evaluate_rollouts(
                model=model,
                normalizer=make_normalizer(),
                device="cpu",
                subset=subset,
                settings=dict(trials_per_task=3, seed=7, execute_action_steps=1, max_env_steps=9),
            )

        # Three trials over two demos: a twice (repeat 0 and 1), b once (repeat 0).
        self.assertEqual(
            [(trial["task"], trial["episode"], trial["repeat"]) for trial in trials],
            [("pick", "a", 0), ("pick", "b", 0), ("pick", "a", 1)],
        )
        self.assertEqual(trials, repeated)
        self.assertEqual([run[0] for run in runs[:3]], ["a", "b", "a"])
        # Repeats share the starting state and env seed but get fresh policy noise.
        self.assertEqual(trials[0]["env_seed"], trials[2]["env_seed"])
        self.assertNotEqual(trials[0]["policy_seed"], trials[2]["policy_seed"])
        self.assertNotEqual(runs[0], runs[2])
        self.assertEqual(runs[:3], runs[3:])
        self.assertTrue(model.training)
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_summary_uses_unweighted_task_average(self):
        """Overall score is the mean of task rates, not pooled trial successes."""
        trials = [
            *[{"task": "first", "success": True} for _ in range(8)],
            *[{"task": "first", "success": False} for _ in range(2)],
            *[{"task": "second", "success": True} for _ in range(2)],
            *[{"task": "second", "success": False} for _ in range(3)],
        ]
        summary = summarize_rollouts(trials=trials)
        self.assertEqual(summary["per_task"]["first"]["trials"], 10)
        self.assertEqual(summary["per_task"]["second"]["successes"], 2)
        self.assertEqual(summary["per_task"]["first"]["success_rate"], 0.8)
        self.assertEqual(summary["per_task"]["second"]["success_rate"], 0.4)
        self.assertAlmostEqual(summary["overall"]["success_rate"], 0.6)
        self.assertNotAlmostEqual(summary["overall"]["success_rate"], 10 / 15)

    def test_equal_macro_scores_are_bit_identical(self):
        """Mathematically equal task averages compare equal despite float rounding."""
        def make_trials(first, second):
            return (
                [{"task": "first", "success": index < first} for index in range(10)]
                + [{"task": "second", "success": index < second} for index in range(10)]
            )
        earlier = summarize_rollouts(trials=make_trials(3, 0))
        later = summarize_rollouts(trials=make_trials(1, 2))
        self.assertEqual(
            earlier["overall"]["success_rate"],
            later["overall"]["success_rate"],
        )
        self.assertEqual(earlier["overall"]["success_rate"], 0.15)

    def test_tasks_open_their_own_demo_file(self):
        """Repeated demo names must resolve to the HDF5 file of their own task."""
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("first", "demo_0"), ("second", "demo_0")],
                task_files={"first": "first_demo.hdf5", "second": "second_demo.hdf5"},
            ),
            indices=[0, 1],
        )
        opened = []

        def open_episode(*, demo_file, episode_name):
            opened.append((demo_file, episode_name))
            return nullcontext((demo_file, "task", {}))

        def run_episode(*, env, **kwargs):
            return (True, 1, "success")

        simulator = SimpleNamespace(open_episode=open_episode, run_episode=run_episode)
        with patch.dict("sys.modules", {"nano_pi0.rollout": simulator}):
            trials = evaluate_rollouts(
                model=torch.nn.Identity(),
                normalizer=make_normalizer(),
                device="cpu",
                subset=subset,
                settings=dict(trials_per_task=2, seed=0, execute_action_steps=1, max_env_steps=1),
            )
        self.assertEqual(
            opened,
            [("first_demo.hdf5", "demo_0")] * 2 + [("second_demo.hdf5", "demo_0")] * 2,
        )
        self.assertEqual([trial["task"] for trial in trials], ["first", "first", "second", "second"])

    def test_task_without_held_out_episodes_is_rejected(self):
        """Every task in the dataset must contribute validation states."""
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("first", "demo_0")],
                task_files={"first": "first_demo.hdf5", "second": "second_demo.hdf5"},
            ),
            indices=[0],
        )
        with patch.dict("sys.modules", {"nano_pi0.rollout": SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError, "second"):
                evaluate_rollouts(
                    model=torch.nn.Identity(),
                    normalizer=make_normalizer(),
                    device="cpu",
                    subset=subset,
                    settings=dict(trials_per_task=1, seed=0, execute_action_steps=1, max_env_steps=1),
                )
