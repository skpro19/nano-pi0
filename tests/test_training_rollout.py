"""Test per-task rollout scheduling and aggregation without LIBERO."""

from contextlib import nullcontext
from types import SimpleNamespace
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nano_pi0.normalizer import Normalizer
from nano_pi0.training import rollout as training_rollout
from nano_pi0.training.rollout import (
    evaluate_rollouts,
    evaluate_rollouts_sequential,
    summarize_rollouts,
)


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
        model.train()
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("pick", "train"), ("pick", "a"), ("pick", "a"), ("pick", "b")],
                task_files={"pick": "pick_demo.hdf5"},
            ),
            indices=[1, 2, 3],
        )
        calls = []

        def evaluate_parallel(*, policy, jobs, settings, width, batch_size):
            self.assertFalse(model.training)
            calls.append((jobs, width, batch_size, settings))
            return [
                {**job, "success": job["episode"] == "a", "steps": 3 if job["episode"] == "a" else 9,
                 "exit_reason": "success" if job["episode"] == "a" else "step_limit"}
                for job in jobs
            ]

        settings = dict(
            trials_per_task=3, seed=7, execute_action_steps=1, max_env_steps=9,
            width=4, batch_size=2,
        )
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        with patch.object(training_rollout, "evaluate_parallel", side_effect=evaluate_parallel):
            trials = evaluate_rollouts(
                model=model,
                normalizer=make_normalizer(),
                device="cpu",
                subset=subset,
                settings=settings,
            )
            repeated = evaluate_rollouts(
                model=model,
                normalizer=make_normalizer(),
                device="cpu",
                subset=subset,
                settings=settings,
            )

        # Three trials over two demos: a twice (repeat 0 and 1), b once (repeat 0).
        self.assertEqual(
            [(trial["task"], trial["episode"], trial["repeat"]) for trial in trials],
            [("pick", "a", 0), ("pick", "b", 0), ("pick", "a", 1)],
        )
        self.assertEqual(trials, repeated)
        jobs, width, batch_size, passed = calls[0]
        self.assertEqual((width, batch_size), (4, 2))
        self.assertEqual(passed, settings)
        self.assertEqual([job["demo_file"] for job in jobs], ["pick_demo.hdf5"] * 3)
        # Repeats share the starting state and env seed but get fresh policy noise.
        self.assertEqual(jobs[0]["env_seed"], jobs[2]["env_seed"])
        self.assertNotEqual(jobs[0]["policy_seed"], jobs[2]["policy_seed"])
        self.assertTrue(model.training)
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_sequential_evaluator_keeps_seeded_trial_streams(self):
        """The baseline benchmark path keeps the original per-trial seed streams."""
        model = torch.nn.Identity()
        model.train()
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("pick", "a"), ("pick", "b")],
                task_files={"pick": "pick_demo.hdf5"},
            ),
            indices=[0, 1],
        )
        runs = []

        def open_episode(*, demo_file, episode_name):
            return nullcontext((episode_name, "task", {}))

        def run_episode(*, env, **kwargs):
            self.assertFalse(model.training)
            runs.append((env, random.random(), np.random.rand(), torch.rand(()).item()))
            return (True, 3, "success") if env == "a" else (False, 9, "step_limit")

        simulator = SimpleNamespace(open_episode=open_episode, run_episode=run_episode)
        settings = dict(
            trials_per_task=3, seed=7, execute_action_steps=1, max_env_steps=9,
            width=16, batch_size=16,
        )
        with patch.dict("sys.modules", {"nano_pi0.rollout": simulator}):
            trials = evaluate_rollouts_sequential(
                model=model,
                normalizer=make_normalizer(),
                device="cpu",
                subset=subset,
                settings=settings,
            )
        self.assertEqual(
            [(trial["task"], trial["episode"], trial["repeat"]) for trial in trials],
            [("pick", "a", 0), ("pick", "b", 0), ("pick", "a", 1)],
        )
        self.assertEqual(trials[0]["env_seed"], trials[2]["env_seed"])
        self.assertNotEqual(trials[0]["policy_seed"], trials[2]["policy_seed"])
        self.assertEqual([run[0] for run in runs], ["a", "b", "a"])
        self.assertNotEqual(runs[0], runs[2])
        self.assertNotIn("demo_file", trials[0])
        self.assertTrue(model.training)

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

        def evaluate_parallel(*, jobs, **kwargs):
            opened.extend((job["task"], job["demo_file"], job["episode"]) for job in jobs)
            return [
                {**job, "success": True, "steps": 1, "exit_reason": "success"}
                for job in jobs
            ]

        with patch.object(training_rollout, "evaluate_parallel", side_effect=evaluate_parallel):
            trials = evaluate_rollouts(
                model=torch.nn.Identity(),
                normalizer=make_normalizer(),
                device="cpu",
                subset=subset,
                settings=dict(
                    trials_per_task=2, seed=0, execute_action_steps=1, max_env_steps=1,
                    width=2, batch_size=2,
                ),
            )
        self.assertEqual(
            opened,
            [("first", "first_demo.hdf5", "demo_0")] * 2
            + [("second", "second_demo.hdf5", "demo_0")] * 2,
        )
        self.assertEqual([trial["task"] for trial in trials], ["first", "first", "second", "second"])
        self.assertNotIn("demo_file", trials[0])

    def test_task_without_held_out_episodes_is_rejected(self):
        """Every task in the dataset must contribute validation states."""
        subset = SimpleNamespace(
            dataset=SimpleNamespace(
                episode_key=[("first", "demo_0")],
                task_files={"first": "first_demo.hdf5", "second": "second_demo.hdf5"},
            ),
            indices=[0],
        )
        with patch.object(training_rollout, "evaluate_parallel") as parallel:
            with self.assertRaisesRegex(ValueError, "second"):
                evaluate_rollouts(
                    model=torch.nn.Identity(),
                    normalizer=make_normalizer(),
                    device="cpu",
                    subset=subset,
                    settings=dict(
                        trials_per_task=1, seed=0, execute_action_steps=1, max_env_steps=1,
                        width=2, batch_size=2,
                    ),
                )
            parallel.assert_not_called()
