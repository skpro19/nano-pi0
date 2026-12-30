"""Test the multi-task rollout CLI schedule and terminal status without LIBERO."""

from contextlib import contextmanager
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import rollout as rollout_cli


def _checkpoint_state():
    return {
        "config": {
            "dataset": {
                "root": "datasets/libero_spatial",
                "tasks": ["task_a", "task_b"],
            },
            "rollout": {"seed": 7, "num_action_steps": 10},
        },
    }


def _task_files():
    return {
        "task_a": Path("datasets/libero_spatial/task_a_demo.hdf5"),
        "task_b": Path("datasets/libero_spatial/task_b_demo.hdf5"),
    }


class ArgumentTests(unittest.TestCase):
    def test_defaults(self):
        args = rollout_cli.parse_args(argv=["--checkpoint", "best.pt"])
        self.assertEqual(args.checkpoint, Path("best.pt"))
        self.assertEqual(args.episode, "demo_0")
        self.assertEqual(args.execute_steps, 10)
        self.assertEqual(args.max_steps, 220)
        self.assertIsNone(args.num_action_steps)

    def test_num_action_steps_override(self):
        args = rollout_cli.parse_args(argv=[
            "--checkpoint", "best.pt",
            "--num-action-steps", "5",
        ])
        self.assertEqual(args.num_action_steps, 5)
        self.assertIsNone(args.episodes_per_task)
        self.assertIsNone(args.task)

    def test_task_can_be_selected_with_suite(self):
        args = rollout_cli.parse_args(argv=[
            "--checkpoint", "best.pt",
            "--episodes-per-task", "2",
            "--task", "task_a",
        ])
        self.assertEqual(args.task, "task_a")
        self.assertEqual(args.episodes_per_task, 2)

    def test_explicit_single_demo_arguments_are_preserved(self):
        args = rollout_cli.parse_args(argv=[
            "--checkpoint", "best.pt",
            "--task", "task_a",
            "--demo-file", "custom.hdf5",
            "--episode", "demo_3",
            "--libero-checkout", "libero",
        ])
        self.assertEqual(args.task, "task_a")
        self.assertEqual(args.demo_file, Path("custom.hdf5"))
        self.assertEqual(args.episode, "demo_3")
        self.assertEqual(args.libero_checkout, Path("libero"))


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


class SuiteRunnerTests(unittest.TestCase):
    def test_runner_uses_benchmark_jobs_and_initial_states(self):
        jobs = [
            {"task": "task_b", "demo_file": "b.hdf5", "state_index": 4,
             "env_seed": 1, "policy_seed": 2},
            {"task": "task_a", "demo_file": "a.hdf5", "state_index": 0,
             "env_seed": 3, "policy_seed": 4},
            {"task": "task_b", "demo_file": "b.hdf5", "state_index": 1,
             "env_seed": 1, "policy_seed": 5},
            {"task": "task_a", "demo_file": "a.hdf5", "state_index": 2,
             "env_seed": 6, "policy_seed": 7},
        ]
        opened = []
        runs = []

        @contextmanager
        def fake_open_benchmark_episode(*, demo_file, state_index, libero_checkout):
            opened.append((demo_file, state_index, libero_checkout))
            yield demo_file, state_index, {}

        def fake_run_episode(*, env, instruction, obs, policy, num_action_steps,
                             execute_action_steps, max_env_steps, viewer):
            runs.append((env, instruction, num_action_steps, execute_action_steps,
                         max_env_steps, viewer))
            return env == "b.hdf5", 4, "success"

        stream = io.StringIO()
        with (
            patch.object(rollout_cli, "_rollout_jobs", return_value=jobs) as rollout_jobs,
            patch.object(rollout_cli, "open_benchmark_episode", fake_open_benchmark_episode),
            patch.object(rollout_cli, "run_episode", fake_run_episode),
            patch.object(rollout_cli.torch, "manual_seed"),
        ):
            results = rollout_cli.run_suite(
                policy={"model": "policy", "task_files": _task_files()},
                checkpoint_state=_checkpoint_state(),
                episodes_per_task=2,
                seed=7,
                num_action_steps=5,
                execute_action_steps=10,
                max_env_steps=220,
                libero_checkout=Path("libero"),
                viewer_enabled=False,
                stream=stream,
            )
        rollout_jobs.assert_called_once_with(
            task_files=_task_files(),
            settings={"seed": 7, "trials_per_task": 2},
        )
        self.assertEqual(len(results), 4)
        self.assertEqual(opened, [
            ("b.hdf5", 4, Path("libero")),
            ("a.hdf5", 0, Path("libero")),
            ("b.hdf5", 1, Path("libero")),
            ("a.hdf5", 2, Path("libero")),
        ])
        self.assertEqual(runs, [
            ("b.hdf5", 4, 5, 10, 220, None),
            ("a.hdf5", 0, 5, 10, 220, None),
            ("b.hdf5", 1, 5, 10, 220, None),
            ("a.hdf5", 2, 5, 10, 220, None),
        ])
        output = stream.getvalue()
        self.assertIn("currently rolling out => task_b\ntask_b ==> [1 / 2]\n", output)
        self.assertIn("currently rolling out => task_a\ntask_a ==> [1 / 2]\n", output)
        self.assertIn("task_b ==> [2 / 2]\n", output)
        self.assertIn("completed 4/4 episodes: 2/4 successes", output)
        self.assertIn("task_a ==> [0 / 2] successes", output)
        self.assertIn("task_b ==> [2 / 2] successes", output)

    def test_selected_task_limits_suite_work(self):
        jobs = [
            {"task": "task_b", "demo_file": "b.hdf5", "state_index": 0,
             "env_seed": 1, "policy_seed": 2},
        ]

        @contextmanager
        def fake_open_benchmark_episode(*, demo_file, state_index, libero_checkout):
            yield demo_file, state_index, {}

        stream = io.StringIO()
        with (
            patch.object(rollout_cli, "_rollout_jobs", return_value=jobs) as rollout_jobs,
            patch.object(rollout_cli, "open_benchmark_episode", fake_open_benchmark_episode),
            patch.object(rollout_cli, "run_episode", return_value=(True, 3, "success")),
            patch.object(rollout_cli.torch, "manual_seed"),
        ):
            results = rollout_cli.run_suite(
                policy={"model": "policy", "task_files": _task_files()},
                checkpoint_state=_checkpoint_state(),
                episodes_per_task=1,
                seed=7,
                num_action_steps=10,
                execute_action_steps=10,
                max_env_steps=220,
                libero_checkout=Path("libero"),
                viewer_enabled=False,
                task="task_b",
                stream=stream,
            )
        rollout_jobs.assert_called_once_with(
            task_files={"task_b": _task_files()["task_b"]},
            settings={"seed": 7, "trials_per_task": 1},
        )
        self.assertEqual(len(results), 1)
        self.assertIn("task_b ==> [1 / 1] successes", stream.getvalue())
        self.assertNotIn("task_a", stream.getvalue())

    def test_unknown_selected_task_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "task_c"):
            rollout_cli.run_suite(
                policy={"model": "policy", "task_files": _task_files()},
                checkpoint_state=_checkpoint_state(),
                episodes_per_task=1,
                seed=7,
                num_action_steps=10,
                execute_action_steps=10,
                max_env_steps=220,
                libero_checkout=Path("libero"),
                viewer_enabled=False,
                task="task_c",
            )

    def test_viewer_close_stops_remaining_episodes(self):
        jobs = [
            {"task": "task_a", "demo_file": "a.hdf5", "state_index": 0,
             "env_seed": 1, "policy_seed": 2},
            {"task": "task_b", "demo_file": "b.hdf5", "state_index": 0,
             "env_seed": 3, "policy_seed": 4},
        ]

        @contextmanager
        def fake_open_benchmark_episode(*, demo_file, state_index, libero_checkout):
            yield demo_file, state_index, {}

        def fake_run_episode(**kwargs):
            return False, 1, "viewer_closed"

        @contextmanager
        def fake_live_viewer(env, *, label=None):
            yield object()

        stream = io.StringIO()
        with (
            patch.object(rollout_cli, "_rollout_jobs", return_value=jobs),
            patch.object(rollout_cli, "open_benchmark_episode", fake_open_benchmark_episode),
            patch.object(rollout_cli, "live_viewer", fake_live_viewer),
            patch.object(rollout_cli, "run_episode", fake_run_episode),
            patch.object(rollout_cli.torch, "manual_seed"),
        ):
            results = rollout_cli.run_suite(
                policy={"task_files": _task_files()},
                checkpoint_state=_checkpoint_state(),
                episodes_per_task=1,
                seed=7,
                num_action_steps=10,
                execute_action_steps=10,
                max_env_steps=220,
                libero_checkout=Path("libero"),
                viewer_enabled=True,
                stream=stream,
            )
        self.assertEqual(len(results), 1)
        self.assertIn("stopped early (viewer closed)", stream.getvalue())


class SingleReplayTests(unittest.TestCase):
    def test_explicit_demo_override_replays_selected_episode(self):
        opened = []
        runs = []

        @contextmanager
        def fake_open_episode(*, demo_file, episode_name, libero_checkout):
            opened.append((demo_file, episode_name, libero_checkout))
            yield "env", "instruction", {"obs": 1}

        def fake_run_episode(*, env, instruction, obs, policy, num_action_steps,
                             execute_action_steps, max_env_steps, viewer):
            runs.append((env, instruction, obs, num_action_steps, execute_action_steps,
                         max_env_steps))
            return True, 5, "success"

        args = SimpleNamespace(
            task="task_b",
            demo_file=Path("custom.hdf5"),
            episode="demo_3",
            libero_checkout=Path("libero"),
            execute_steps=10,
            max_steps=220,
            viewer=False,
        )
        with (
            patch.object(rollout_cli, "open_episode", fake_open_episode),
            patch.object(rollout_cli, "run_episode", fake_run_episode),
        ):
            status = rollout_cli._run_single(
                args=args,
                policy={"task_files": _task_files()},
                num_action_steps=10,
            )
        self.assertEqual(status, 0)
        self.assertEqual(opened, [(Path("custom.hdf5"), "demo_3", Path("libero"))])
        self.assertEqual(runs, [("env", "instruction", {"obs": 1}, 10, 10, 220)])


class MainTests(unittest.TestCase):
    def test_suite_allows_selected_task_and_defaults_seed(self):
        args = SimpleNamespace(
            checkpoint=Path("best.pt"),
            task="task_b",
            demo_file=None,
            episode="demo_0",
            episodes_per_task=2,
            seed=None,
            num_action_steps=None,
            execute_steps=10,
            max_steps=220,
            viewer=False,
            libero_checkout=Path("libero"),
        )
        results = [{"task": "task_b"}] * 2
        with (
            patch.object(rollout_cli, "parse_args", return_value=args),
            patch.object(rollout_cli.torch.cuda, "is_available", return_value=True),
            patch.object(
                rollout_cli,
                "load_policy",
                return_value={
                    "task_files": _task_files(),
                    "config": _checkpoint_state()["config"],
                },
            ) as load,
            patch.object(rollout_cli, "run_suite", return_value=results) as suite,
        ):
            status = rollout_cli.main()
        self.assertEqual(status, 0)
        load.assert_called_once_with(ckpt_path=Path("best.pt"), device=rollout_cli.torch.device("cuda"))
        self.assertEqual(suite.call_args.kwargs["task"], "task_b")
        self.assertEqual(suite.call_args.kwargs["seed"], 7)
        self.assertEqual(suite.call_args.kwargs["num_action_steps"], 10)
        self.assertEqual(suite.call_args.kwargs["max_env_steps"], 220)

    def test_suite_rejects_demo_file_override(self):
        args = SimpleNamespace(
            checkpoint=Path("best.pt"),
            task=None,
            demo_file=Path("custom.hdf5"),
            episode="demo_0",
            episodes_per_task=1,
            seed=7,
            num_action_steps=None,
            execute_steps=10,
            max_steps=220,
            viewer=False,
            libero_checkout=Path("libero"),
        )
        with (
            patch.object(rollout_cli, "parse_args", return_value=args),
            patch.object(rollout_cli.torch.cuda, "is_available", return_value=True),
            patch.object(
                rollout_cli,
                "load_policy",
                return_value={
                    "task_files": _task_files(),
                    "config": _checkpoint_state()["config"],
                },
            ),
            self.assertRaisesRegex(ValueError, "--demo-file"),
        ):
            rollout_cli.main()


if __name__ == "__main__":
    unittest.main()
