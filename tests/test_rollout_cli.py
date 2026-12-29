"""Test the multi-task rollout CLI schedule and terminal status without LIBERO."""

from contextlib import contextmanager
import io
import random
import unittest
from unittest.mock import patch

from scripts import rollout as rollout_cli
from nano_pi0.training.rollout import _trial_seed


def _checkpoint_state():
    return {
        "config": {
            "dataset": {
                "root": "datasets/libero_spatial",
                "tasks": ["task_a", "task_b"],
            },
            "rollout": {"seed": 7},
        },
        "episode_split": {
            "train": [],
            "validation": [
                ["task_a", "demo_1"],
                ["task_b", "demo_0"],
                ["task_a", "demo_1"],
                ["task_a", "demo_0"],
            ],
            "fingerprint": "abc",
        },
    }


class SuiteStatusTests(unittest.TestCase):
    def test_plain_output_prints_both_lines_per_episode(self):
        stream = io.StringIO()
        status = rollout_cli.SuiteStatus(stream=stream, total_per_task=10)
        status.rolling_out(task="task_a")
        status.rolling_out(task="task_b")
        self.assertEqual(
            stream.getvalue(),
            "currently rolling out => task_a\n"
            "task_a ==> [1 / 10]\n"
            "currently rolling out => task_b\n"
            "task_b ==> [1 / 10]\n",
        )

    def test_interactive_output_rewrites_the_two_line_block(self):
        class TtyStream(io.StringIO):
            def isatty(self):
                return True

        stream = TtyStream()
        status = rollout_cli.SuiteStatus(stream=stream, total_per_task=10)
        status.rolling_out(task="task_a")
        status.rolling_out(task="task_a")
        output = stream.getvalue()
        self.assertIn("currently rolling out => task_a\n", output)
        self.assertIn("\x1b[2Ktask_a ==> [1 / 10]\n", output)
        self.assertIn("\x1b[2A\x1b[2Kcurrently rolling out => task_a\n", output)
        self.assertIn("\x1b[2Ktask_a ==> [2 / 10]\n", output)


class SuiteScheduleTests(unittest.TestCase):
    def test_jobs_cover_each_task_with_held_out_cycles_and_stable_seeds(self):
        jobs = rollout_cli.build_suite_jobs(
            checkpoint_state=_checkpoint_state(),
            episodes_per_task=3,
            seed=7,
        )
        self.assertEqual(len(jobs), 6)
        self.assertEqual([job["task"] for job in jobs].count("task_a"), 3)
        self.assertEqual([job["task"] for job in jobs].count("task_b"), 3)
        self.assertEqual(
            jobs,
            rollout_cli.build_suite_jobs(
                checkpoint_state=_checkpoint_state(),
                episodes_per_task=3,
                seed=7,
            ),
        )
        # A different schedule seed remains a valid shuffled schedule with same identities.
        other = rollout_cli.build_suite_jobs(
            checkpoint_state=_checkpoint_state(),
            episodes_per_task=3,
            seed=8,
        )
        self.assertEqual(sorted(job["task"] for job in other), sorted(job["task"] for job in jobs))

        by_task = {}
        for job in jobs:
            by_task.setdefault(job["task"], []).append(job)
        self.assertEqual(
            sorted((job["episode"], job["repeat"]) for job in by_task["task_a"]),
            [("demo_0", 0), ("demo_1", 0), ("demo_1", 1)],
        )
        self.assertEqual(
            sorted((job["episode"], job["repeat"]) for job in by_task["task_b"]),
            [("demo_0", 0), ("demo_0", 1), ("demo_0", 2)],
        )
        for job in jobs:
            self.assertEqual(
                job["env_seed"],
                _trial_seed(base_seed=7, task=job["task"], episode=job["episode"],
                            repeat=0, stream="env"),
            )
            self.assertEqual(
                job["policy_seed"],
                _trial_seed(base_seed=7, task=job["task"], episode=job["episode"],
                            repeat=job["repeat"], stream="policy"),
            )
        self.assertNotEqual(
            [job["task"] for job in jobs],
            ["task_a", "task_a", "task_a", "task_b", "task_b", "task_b"],
        )

    def test_missing_held_out_task_is_rejected(self):
        state = _checkpoint_state()
        state["episode_split"]["validation"] = [["task_a", "demo_0"]]
        with self.assertRaisesRegex(ValueError, "task_b"):
            rollout_cli.build_suite_jobs(
                checkpoint_state=state,
                episodes_per_task=2,
                seed=7,
            )


class SuiteRunnerTests(unittest.TestCase):
    def test_runner_logs_progress_and_summarizes_results(self):
        jobs = [
            {"task": "task_b", "demo_file": "b.hdf5", "episode": "demo_0", "repeat": 0,
             "env_seed": 1, "policy_seed": 2},
            {"task": "task_a", "demo_file": "a.hdf5", "episode": "demo_1", "repeat": 0,
             "env_seed": 3, "policy_seed": 4},
            {"task": "task_b", "demo_file": "b.hdf5", "episode": "demo_0", "repeat": 1,
             "env_seed": 1, "policy_seed": 5},
            {"task": "task_a", "demo_file": "a.hdf5", "episode": "demo_0", "repeat": 0,
             "env_seed": 6, "policy_seed": 7},
        ]
        opened = []
        runs = []

        @contextmanager
        def fake_open_episode(*, demo_file, episode_name, libero_checkout):
            opened.append((demo_file, episode_name))
            yield demo_file, episode_name, {}

        def fake_run_episode(*, env, instruction, obs, policy, execute_action_steps,
                             max_env_steps, viewer):
            runs.append((env, instruction, execute_action_steps, max_env_steps, viewer))
            return env == "b.hdf5", 4, "success"

        stream = io.StringIO()
        with (
            patch.object(rollout_cli, "build_suite_jobs", return_value=jobs),
            patch.object(rollout_cli, "open_episode", fake_open_episode),
            patch.object(rollout_cli, "run_episode", fake_run_episode),
            patch.object(rollout_cli.torch, "manual_seed"),
        ):
            results = rollout_cli.run_suite(
                policy={"model": "policy"},
                checkpoint_state=_checkpoint_state(),
                episodes_per_task=2,
                seed=7,
                execute_action_steps=10,
                max_env_steps=300,
                libero_checkout="libero",
                viewer_enabled=False,
                stream=stream,
            )
        self.assertEqual(len(results), 4)
        self.assertEqual(opened, [
            ("b.hdf5", "demo_0"),
            ("a.hdf5", "demo_1"),
            ("b.hdf5", "demo_0"),
            ("a.hdf5", "demo_0"),
        ])
        self.assertEqual(runs, [
            ("b.hdf5", "demo_0", 10, 300, None),
            ("a.hdf5", "demo_1", 10, 300, None),
            ("b.hdf5", "demo_0", 10, 300, None),
            ("a.hdf5", "demo_0", 10, 300, None),
        ])
        output = stream.getvalue()
        self.assertIn("currently rolling out => task_b\ntask_b ==> [1 / 2]\n", output)
        self.assertIn("currently rolling out => task_a\ntask_a ==> [1 / 2]\n", output)
        self.assertIn("task_b ==> [2 / 2]\n", output)
        self.assertIn("completed 4/4 episodes: 2/4 successes", output)
        self.assertIn("task_a ==> [0 / 2] successes", output)
        self.assertIn("task_b ==> [2 / 2] successes", output)

    def test_viewer_close_stops_remaining_episodes(self):
        jobs = [
            {"task": "task_a", "demo_file": "a.hdf5", "episode": "demo_0", "repeat": 0,
             "env_seed": 1, "policy_seed": 2},
            {"task": "task_b", "demo_file": "b.hdf5", "episode": "demo_0", "repeat": 0,
             "env_seed": 3, "policy_seed": 4},
        ]

        @contextmanager
        def fake_open_episode(*, demo_file, episode_name, libero_checkout):
            yield demo_file, episode_name, {}

        def fake_run_episode(**kwargs):
            return False, 1, "viewer_closed"

        @contextmanager
        def fake_live_viewer(env, *, label=None):
            yield object()

        stream = io.StringIO()
        with (
            patch.object(rollout_cli, "build_suite_jobs", return_value=jobs),
            patch.object(rollout_cli, "open_episode", fake_open_episode),
            patch.object(rollout_cli, "live_viewer", fake_live_viewer),
            patch.object(rollout_cli, "run_episode", fake_run_episode),
            patch.object(rollout_cli.torch, "manual_seed"),
        ):
            results = rollout_cli.run_suite(
                policy={},
                checkpoint_state=_checkpoint_state(),
                episodes_per_task=1,
                seed=7,
                execute_action_steps=10,
                max_env_steps=300,
                libero_checkout="libero",
                viewer_enabled=True,
                stream=stream,
            )
        self.assertEqual(len(results), 1)
        self.assertIn("stopped early (viewer closed)", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
