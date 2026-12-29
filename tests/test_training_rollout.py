"""Test fixed-state rollout scheduling and aggregation without LIBERO."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from nano_pi0.normalizer import Normalizer
from nano_pi0.training import rollout as training_rollout
from nano_pi0.training.rollout import (
    _rollout_jobs,
    _trial_seed,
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
    def test_rollout_jobs_use_fixed_state_indices_and_stable_seeds(self):
        """Every task runs indices 0..trials-1 with task-local init seeds."""
        task_files = {
            "first": Path("first_demo.hdf5"),
            "second": Path("second_demo.hdf5"),
        }
        settings = dict(trials_per_task=3, seed=7)
        jobs = _rollout_jobs(task_files=task_files, settings=settings)
        self.assertEqual(len(jobs), 6)
        for job in jobs:
            self.assertEqual(set(job), {
                "task", "demo_file", "state_index", "env_seed", "policy_seed",
            })
            self.assertIsInstance(job["state_index"], int)
            episode = f"init_{job['state_index']}"
            self.assertEqual(job["demo_file"], task_files[job["task"]])
            self.assertEqual(
                job["env_seed"],
                _trial_seed(base_seed=7, task=job["task"], episode=episode,
                            repeat=0, stream="env"),
            )
            self.assertEqual(
                job["policy_seed"],
                _trial_seed(base_seed=7, task=job["task"], episode=episode,
                            repeat=0, stream="policy"),
            )
        self.assertEqual(
            [(job["task"], job["state_index"]) for job in jobs],
            [("first", 0), ("first", 1), ("first", 2),
             ("second", 0), ("second", 1), ("second", 2)],
        )
        self.assertEqual(
            jobs,
            _rollout_jobs(task_files=task_files, settings=settings),
        )

    def test_parallel_evaluator_uses_task_files_and_isolates_rng(self):
        """Each task contributes fixed states in order, and trials drop demo paths."""
        model = torch.nn.Identity()
        model.train()
        task_files = {
            "first": Path("first_demo.hdf5"),
            "second": Path("second_demo.hdf5"),
        }
        calls = []

        def evaluate_parallel(*, policy, jobs, settings, width, batch_size):
            self.assertFalse(model.training)
            calls.append((jobs, width, batch_size, settings))
            return [
                {**job,
                 "success": job["state_index"] == 0,
                 "steps": 3 if job["state_index"] == 0 else 9,
                 "exit_reason": "success" if job["state_index"] == 0 else "step_limit"}
                for job in jobs
            ]

        settings = dict(
            trials_per_task=2, seed=7, execute_action_steps=1, max_env_steps=9,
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
                task_files=task_files,
                settings=settings,
            )
            repeated = evaluate_rollouts(
                model=model,
                normalizer=make_normalizer(),
                device="cpu",
                task_files=task_files,
                settings=settings,
            )

        self.assertEqual(trials, repeated)
        self.assertEqual(
            [(trial["task"], trial["state_index"]) for trial in trials],
            [("first", 0), ("first", 1), ("second", 0), ("second", 1)],
        )
        jobs, width, batch_size, passed = calls[0]
        self.assertEqual((width, batch_size), (4, 2))
        self.assertEqual(passed, settings)
        self.assertEqual(
            jobs,
            _rollout_jobs(task_files=task_files, settings=settings),
        )
        self.assertNotIn("demo_file", trials[0])
        self.assertEqual(trials[0]["state_index"], 0)
        self.assertTrue(model.training)
        self.assertEqual(random.getstate(), python_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))

    def test_sequential_evaluator_uses_benchmark_episode_and_seed_streams(self):
        """The baseline path restores each fixed state with its own isolated seeds."""
        model = torch.nn.Identity()
        model.train()
        task_files = {"pick": Path("pick_demo.hdf5")}
        settings = dict(
            trials_per_task=3, seed=7, execute_action_steps=1, max_env_steps=9,
            width=16, batch_size=16,
        )
        jobs = _rollout_jobs(task_files=task_files, settings=settings)
        opened = []
        runs = []

        def open_benchmark_episode(*, demo_file, state_index):
            opened.append((demo_file, state_index))
            return nullcontext((state_index, "task", {}))

        def run_episode(*, env, **kwargs):
            self.assertFalse(model.training)
            job = jobs[env]
            self.assertEqual(
                random.random(),
                random.Random(job["env_seed"]).random(),
            )
            self.assertEqual(
                np.random.rand(),
                np.random.RandomState(job["env_seed"]).rand(),
            )
            self.assertEqual(
                torch.rand(()),
                torch.rand((), generator=torch.Generator().manual_seed(job["policy_seed"])),
            )
            runs.append(env)
            return (True, 3, "success") if env == 0 else (False, 9, "step_limit")

        simulator = SimpleNamespace(
            open_benchmark_episode=open_benchmark_episode,
            run_episode=run_episode,
        )
        with patch.dict("sys.modules", {"nano_pi0.rollout": simulator}):
            trials = evaluate_rollouts_sequential(
                model=model,
                normalizer=make_normalizer(),
                device="cpu",
                task_files=task_files,
                settings=settings,
            )
        self.assertEqual(opened, [(task_files["pick"], index) for index in range(3)])
        self.assertEqual(runs, [0, 1, 2])
        self.assertEqual(
            [(trial["task"], trial["state_index"]) for trial in trials],
            [("pick", 0), ("pick", 1), ("pick", 2)],
        )
        self.assertEqual(trials[0]["success"], True)
        self.assertEqual(trials[1]["exit_reason"], "step_limit")
        self.assertNotIn("demo_file", trials[0])
        self.assertTrue(model.training)

    def test_finish_rollout_passes_config_task_files_without_val_loader(self):
        """Training evaluation derives demo paths from config even on resume recovery."""
        from scripts import train as train_script

        run = SimpleNamespace(
            global_step=4,
            model=object(),
            normalizer=object(),
            settings={"enabled": False},
            config={
                "dataset": {"root": "datasets/libero_spatial", "tasks": ["pick"]},
                "rollout": {"trials_per_task": 2},
            },
        )
        task_files = {"pick": Path("pick_demo.hdf5")}
        with (
            patch.object(train_script, "dataset_paths", return_value=task_files) as paths,
            patch.object(
                train_script,
                "evaluate_rollouts",
                return_value=[{"task": "pick", "success": True}],
            ) as evaluate,
        ):
            train_script._finish_rollout(
                run=run,
                device="cpu",
                writer=None,
                tracking=None,
                train_loss=1.0,
                val_loss=None,
            )
        paths.assert_called_once_with(run.config["dataset"])
        evaluate.assert_called_once_with(
            model=run.model,
            normalizer=run.normalizer,
            device="cpu",
            task_files=task_files,
            settings=run.config["rollout"],
        )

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


if __name__ == "__main__":
    unittest.main()
