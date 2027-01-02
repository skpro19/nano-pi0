"""Serial checkpoint evaluation, durable records and metrics logging coverage."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from nano_pi0 import checkpoint_evaluation
from nano_pi0.checkpoint_evaluation import evaluate_checkpoints, evaluate_training_run
from scripts.evaluate_checkpoints import parse_args


class FakeRun:
    """Capture W&B metric definitions and logged history rows."""

    def __init__(self):
        self.logged = []
        self.metrics = []
        self.summary = {}

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def log(self, row):
        self.logged.append(row)


def make_config(
    *,
    seed=42,
    num_steps=30,
    tensorboard_enabled=False,
    log_dir="/tmp/tb",
    wandb_enabled=False):
    return {
        "num_steps": num_steps,
        "dataset": {
            "root": "datasets/libero_spatial",
            "tasks": ["task_a", "task_b"],
        },
        "model": {
            "action_chunk_size": 50,
            "action_expert": {"d_model": 4, "nhead": 2, "num_layers": 1},
        },
        "vlm": {"revision": "rev"},
        "rollout": {
            "enabled": False,
            "num_evaluations": 20,
            "reuse_vlm": False,
            "trials_per_task": 2,
            "num_envs": 4,
            "batch_size": 4,
            "max_env_steps": 20,
            "execute_action_steps": 10,
            "num_action_steps": 10,
            "seed": seed,
        },
        "validation": {"enabled": True, "fraction": 0.1, "every_n_steps": 200},
        "checkpoint": {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 1,
        },
        "tensorboard": {"enabled": tensorboard_enabled, "log_dir": log_dir},
        "wandb": {"enabled": wandb_enabled, "project": "nano-pi0", "group": "v0-baseline"},
    }


def make_checkpoint(
    *,
    path: Path,
    step: int,
    config=None,
    model_identity=None,
    run_id="train-run",
    completed=False):
    state = {
        "format_version": 18,
        "run_id": run_id,
        "global_step": step,
        "config": config or make_config(),
        "episode_split": {"train": [], "validation": [["task_a", "demo_0"]], "fingerprint": "fp"},
        "model_identity": model_identity or {
            "vlm_id": "vlm",
            "vlm_revision": "rev",
            "expert": "ActionExpert",
            "heads": 2,
        },
        "feature_identity": None,
        "action_expert": {"weight": torch.ones(1)},
        "optimizer": {},
        "normalizer": {
            "actions_mean": torch.zeros(7),
            "actions_std": torch.ones(7),
            "robot_states_mean": torch.zeros(9),
            "robot_states_std": torch.ones(9),
            "eps": 1e-8,
        },
        "train_metric": {"total": torch.zeros(()), "count": 0},
        "rng_state": {},
        "train_loss": 0.25,
        "completed": completed,
        "pending_metrics": {},
    }
    torch.save(state, path)
    return path


def fake_trials(*, model, settings):
    """Return deterministic per-task trials whose score depends on the policy marker."""
    results = []
    for task_index, task in enumerate(("task_a", "task_b")):
        for state_index in range(settings["trials_per_task"]):
            if model == "policy-1":
                success = task == "task_a"
            else:
                success = True
            results.append({
                "task": task,
                "state_index": state_index,
                "env_seed": 100 + state_index,
                "policy_seed": 200 + task_index * 10 + state_index,
                "success": success,
                "steps": 3 if success else settings["max_env_steps"],
                "exit_reason": "success" if success else "step_limit",
            })
    return results


class CheckpointEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.config = make_config()
        self.ckpt1 = make_checkpoint(
            path=self.root / "step_00000010.pt", step=10, config=self.config)
        self.ckpt2 = make_checkpoint(
            path=self.root / "step_00000020.pt", step=20, config=self.config)

    def test_serial_evaluation_writes_durable_trial_and_summary_records(self):
        events = []
        policies = {"step_00000010.pt": "policy-1", "step_00000020.pt": "policy-2"}

        def load_policy(*, ckpt_path, device):
            events.append(("load", ckpt_path.name))
            return {
                "model": policies[ckpt_path.name],
                "normalizer": object(),
                "task_files": {"task_a": Path("a.hdf5"), "task_b": Path("b.hdf5")},
            }

        def evaluate_rollouts(
            *,
            model,
            normalizer,
            device,
            task_files,
            settings,
            pool=None,
            use_shared_memory=True,
            use_soft_reset=True,
            sticky_task_routing=True):
            events.append(("eval", model))
            return fake_trials(model=model, settings=settings)

        with (
            patch.object(checkpoint_evaluation, "load_policy", side_effect=load_policy),
            patch.object(checkpoint_evaluation, "evaluate_rollouts", side_effect=evaluate_rollouts),
        ):
            result = evaluate_checkpoints(
                checkpoint_paths=[self.ckpt1, self.ckpt2],
                config=self.config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="eval-run",
                log_metrics=False,
            )

        self.assertEqual(
            events,
            [
                ("load", "step_00000010.pt"),
                ("eval", "policy-1"),
                ("load", "step_00000020.pt"),
                ("eval", "policy-2"),
            ],
        )
        run_dir = Path(result["run_dir"])
        self.assertEqual(run_dir, self.root / "evaluations/eval-run")
        for name in ("manifest.json", "results.json", "trials.jsonl"):
            self.assertTrue((run_dir / name).is_file())
        checkpoint_files = sorted((run_dir / "checkpoints").glob("*.json"))
        self.assertEqual(len(checkpoint_files), 2)
        checkpoints = result["results"]["checkpoints"]
        self.assertEqual([item["step"] for item in checkpoints], [10, 20])
        self.assertAlmostEqual(checkpoints[0]["summary"]["overall"]["success_rate"], 0.5)
        self.assertAlmostEqual(checkpoints[1]["summary"]["overall"]["success_rate"], 1.0)
        self.assertEqual(checkpoints[0]["protocol"]["trials_per_task"], 2)
        self.assertEqual(checkpoints[0]["protocol"]["num_action_steps"], 10)
        lines = (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 8)
        self.assertIn("checkpoint_sha256", lines[0])
        self.assertIn("evaluation_run_id", lines[0])
        self.assertEqual(len(checkpoints[0]["sha256"]), 64)

    def test_checkpoint_config_mismatch_rejects_before_policy_load(self):
        mismatched_config = make_config()
        mismatched_config["dataset"]["tasks"] = ["other_task"]
        mismatched = make_checkpoint(
            path=self.root / "other.pt",
            step=30,
            config=mismatched_config,
        )
        with patch.object(checkpoint_evaluation, "load_policy") as load:
            with self.assertRaisesRegex(ValueError, "does not match evaluation config"):
                evaluate_checkpoints(
                    checkpoint_paths=[self.ckpt1, mismatched],
                    config=self.config,
                    output_dir=self.root / "evaluations",
                    device=torch.device("cpu"),
                    run_id="rejected",
                )
            load.assert_not_called()
        self.assertFalse((self.root / "evaluations/rejected").exists())

    def test_evaluation_config_overrides_checkpoint_rollout_provenance(self):
        checkpoint_config = make_config()
        checkpoint_config["rollout"]["execute_action_steps"] = 10
        checkpoint = make_checkpoint(
            path=self.root / "step_00000030.pt",
            step=30,
            config=checkpoint_config,
        )
        evaluation_config = make_config()
        evaluation_config["rollout"]["execute_action_steps"] = 5
        seen_settings = []

        def evaluate_rollouts(
            *,
            model,
            normalizer,
            device,
            task_files,
            settings,
            pool=None,
            use_shared_memory=True,
            use_soft_reset=True,
            sticky_task_routing=True):
            seen_settings.append(dict(settings))
            return fake_trials(model=model, settings=settings)

        with (
            patch.object(
                checkpoint_evaluation,
                "load_policy",
                return_value={
                    "model": "policy-1",
                    "normalizer": object(),
                    "task_files": {"task_a": Path("a"), "task_b": Path("b")},
                },
            ),
            patch.object(checkpoint_evaluation, "evaluate_rollouts", side_effect=evaluate_rollouts),
        ):
            result = evaluate_checkpoints(
                checkpoint_paths=[checkpoint],
                config=evaluation_config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="override",
                log_metrics=False,
            )

        self.assertEqual(seen_settings[0]["execute_action_steps"], 5)
        self.assertEqual(result["results"]["protocol"]["execute_action_steps"], 5)

    def test_metrics_logged_to_tensorboard_and_wandb_under_eval_run_id(self):
        config = make_config(
            tensorboard_enabled=True,
            log_dir=str(self.root / "tensorboard"),
            wandb_enabled=True,
        )
        ckpt = make_checkpoint(path=self.root / "step_00000012.pt", step=12, config=config)
        fake_run = FakeRun()
        with (
            patch.object(
                checkpoint_evaluation,
                "load_policy",
                return_value={"model": "policy-1", "normalizer": object(), "task_files": {"task_a": Path("a")}},
            ),
            patch.object(
                checkpoint_evaluation,
                "evaluate_rollouts",
                side_effect=lambda *, model, normalizer, device, task_files, settings, pool=None, use_shared_memory=True, use_soft_reset=True, sticky_task_routing=True: [
                    {"task": "task_a", "state_index": 0, "env_seed": 1, "policy_seed": 2,
                     "success": True, "steps": 4, "exit_reason": "success"},
                    {"task": "task_b", "state_index": 0, "env_seed": 3, "policy_seed": 4,
                     "success": False, "steps": 20, "exit_reason": "step_limit"},
                ],
            ),
            patch("wandb.init") as init,
        ):
            init.return_value.__enter__.return_value = fake_run
            result = evaluate_checkpoints(
                checkpoint_paths=[ckpt],
                config=config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="eval-metrics",
                log_metrics=True,
            )

        self.assertEqual(init.call_args.kwargs["id"], "eval-metrics")
        self.assertEqual(len(fake_run.logged), 1)
        row = fake_run.logged[0]
        self.assertEqual(row["global_step"], 12)
        self.assertAlmostEqual(row["eval/overall/success_rate"], 0.5)
        self.assertEqual(row["eval/overall/successes"], 1)
        self.assertEqual(row["eval/overall/trials"], 2)
        self.assertIn("perf/eval_duration_sec", row)
        self.assertAlmostEqual(row["eval/task_a/success_rate"], 1.0)
        self.assertAlmostEqual(row["eval/task_b/success_rate"], 0.0)

        events = EventAccumulator(str(self.root / "tensorboard/eval-metrics/train")).Reload()
        self.assertCountEqual(
            events.Tags()["scalars"],
            [
                "eval/overall/success_rate",
                "eval/overall/successes",
                "eval/overall/trials",
                "perf/eval_duration_sec",
                "eval/task_a/success_rate",
                "eval/task_a/successes",
                "eval/task_a/trials",
                "eval/task_b/success_rate",
                "eval/task_b/successes",
                "eval/task_b/trials",
            ],
        )
        self.assertEqual(events.Scalars("eval/overall/success_rate")[0].step, 12)
        self.assertFalse((self.root / "tensorboard/eval-metrics/val").exists())
        self.assertEqual(result["run_id"], "eval-metrics")

    def test_each_checkpoint_logs_each_task_and_overall_scores(self):
        config = make_config(
            tensorboard_enabled=True,
            log_dir=str(self.root / "tensorboard"),
            wandb_enabled=True,
        )
        first = make_checkpoint(path=self.root / "step_00000010.pt", step=10, config=config)
        second = make_checkpoint(path=self.root / "step_00000020.pt", step=20, config=config)
        fake_run = FakeRun()

        def load_policy(*, ckpt_path, device):
            return {
                "model": "policy-1" if ckpt_path == first else "policy-2",
                "normalizer": object(),
                "task_files": {"task_a": Path("a"), "task_b": Path("b")},
            }

        with (
            patch.object(checkpoint_evaluation, "load_policy", side_effect=load_policy),
            patch.object(
                checkpoint_evaluation,
                "evaluate_rollouts",
                side_effect=lambda *, model, normalizer, device, task_files, settings, pool=None, use_shared_memory=True, use_soft_reset=True, sticky_task_routing=True: fake_trials(
                    model=model, settings=settings
                ),
            ),
            patch("wandb.init") as init,
        ):
            init.return_value.__enter__.return_value = fake_run
            evaluate_checkpoints(
                checkpoint_paths=[first, second],
                config=config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="eval-multi",
                log_metrics=True,
            )

        self.assertEqual([row["global_step"] for row in fake_run.logged], [10, 20])
        for row in fake_run.logged:
            for task in ("task_a", "task_b"):
                self.assertIn(f"eval/{task}/success_rate", row)
                self.assertIn(f"eval/{task}/successes", row)
                self.assertIn(f"eval/{task}/trials", row)
            self.assertIn("eval/overall/success_rate", row)
            self.assertIn("eval/overall/successes", row)
            self.assertIn("eval/overall/trials", row)
        events = EventAccumulator(str(self.root / "tensorboard/eval-multi/train")).Reload()
        for tag in (
            "eval/overall/success_rate",
            "eval/task_a/success_rate",
            "eval/task_b/success_rate",
        ):
            scalars = events.Scalars(tag)
            self.assertEqual([event.step for event in scalars], [10, 20])

    def test_existing_run_directory_is_not_overwritten(self):
        run_dir = self.root / "evaluations/existing"
        run_dir.mkdir(parents=True)
        (run_dir / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "not empty"):
            evaluate_checkpoints(
                checkpoint_paths=[self.ckpt1],
                config=self.config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="existing",
            )

    def test_auto_evaluation_scores_saved_steps_and_logs_without_mirroring(self):
        config = make_config()
        config["checkpoint"] = {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 10,
        }
        checkpoint_dir = self.root / "outputs/checkpoints/train-run"
        checkpoint_dir.mkdir(parents=True)
        for step in (1, 10, 20, 30):
            make_checkpoint(
                path=checkpoint_dir / f"step_{step:08d}.pt",
                step=step,
                config=config,
                completed=step == 30,
            )
        (checkpoint_dir / "latest.pt").write_bytes(b"ignored")
        (checkpoint_dir / "best.pt").write_bytes(b"ignored")
        (checkpoint_dir / "notes.txt").write_text("ignored", encoding="utf-8")

        policies = {
            "step_00000010.pt": "policy-1",
            "step_00000020.pt": "policy-2",
            "step_00000030.pt": "policy-1",
        }
        loaded = []

        def load_policy(*, ckpt_path, device):
            loaded.append(ckpt_path.name)
            return {
                "model": policies[ckpt_path.name],
                "normalizer": object(),
                "task_files": {"task_a": Path("a"), "task_b": Path("b")},
            }

        class FakeTracking:
            """Accept only the explicit non-mirrored evaluation logging hook."""

            def __init__(self):
                self.logged = []

            def log_evaluation(self, *, step, metrics):
                self.logged.append({"step": step, "metrics": dict(metrics)})

        class FakeScalarStream:
            def __init__(self):
                self.calls = []

            def add_scalar(self, tag, value, step):
                self.calls.append((tag, value, step))

        class FakeTensorboard:
            def __init__(self):
                self.train = FakeScalarStream()
                self.flushes = 0

            def flush(self):
                self.flushes += 1

        tracking = FakeTracking()
        tensorboard = FakeTensorboard()
        with (
            patch.object(checkpoint_evaluation, "PROJECT_ROOT", self.root),
            patch.object(checkpoint_evaluation, "load_policy", side_effect=load_policy),
            patch.object(
                checkpoint_evaluation,
                "evaluate_rollouts",
                side_effect=lambda *, model, normalizer, device, task_files, settings, pool=None, use_shared_memory=True, use_soft_reset=True, sticky_task_routing=True: fake_trials(
                    model=model, settings=settings
                ),
            ),
        ):
            result = evaluate_training_run(
                config=config,
                run_id="train-run",
                device=torch.device("cpu"),
                tracking=tracking,
                tensorboard=tensorboard,
            )

        self.assertEqual(
            loaded,
            ["step_00000010.pt", "step_00000020.pt", "step_00000030.pt"],
        )
        self.assertEqual([row["step"] for row in tracking.logged], [10, 20, 30])
        expected_tags = {
            "rollout/overall/success_rate",
            "perf/rollout_duration_sec",
            "rollout/task_a/success_rate",
            "rollout/task_b/success_rate",
        }
        for row in tracking.logged:
            self.assertEqual(set(row["metrics"]), expected_tags)
        self.assertAlmostEqual(tracking.logged[1]["metrics"]["rollout/overall/success_rate"], 1.0)
        self.assertEqual([step for _, _, step in tensorboard.train.calls], [10] * 4 + [20] * 4 + [30] * 4)
        self.assertEqual({tag for tag, _, _ in tensorboard.train.calls}, expected_tags)
        self.assertEqual(tensorboard.flushes, 3)

        run_dir = self.root / "outputs/evaluation/train-run"
        self.assertEqual(Path(result["run_dir"]), run_dir)
        for name in ("manifest.json", "trials.jsonl", "results.json", "best_checkpoint.json"):
            self.assertTrue((run_dir / name).is_file())
        self.assertEqual(len(list((run_dir / "checkpoints").glob("*.json"))), 3)
        self.assertEqual([item["step"] for item in result["results"]["checkpoints"]], [10, 20, 30])
        selection = json.loads((run_dir / "best_checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(selection["selected"]["step"], 20)
        self.assertAlmostEqual(selection["selected"]["overall"]["success_rate"], 1.0)
        self.assertEqual(result["best_checkpoint"]["step"], 20)

    def test_auto_evaluation_includes_step1_only_when_scheduled_or_final(self):
        config = make_config(num_steps=2)
        config["checkpoint"] = {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 1,
        }
        scheduled_dir = self.root / "outputs/checkpoints/scheduled"
        scheduled_dir.mkdir(parents=True)
        for step in (1, 2):
            make_checkpoint(
                path=scheduled_dir / f"step_{step:08d}.pt",
                step=step,
                config=config,
                run_id="scheduled",
                completed=step == 2,
            )

        final_config = make_config(num_steps=1)
        final_config["checkpoint"] = {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 10,
        }
        final_dir = self.root / "outputs/checkpoints/final"
        final_dir.mkdir(parents=True)
        make_checkpoint(
            path=final_dir / "step_00000001.pt",
            step=1,
            config=final_config,
            run_id="final",
            completed=True,
        )

        with (
            patch.object(checkpoint_evaluation, "PROJECT_ROOT", self.root),
            patch.object(
                checkpoint_evaluation,
                "load_policy",
                return_value={"model": "policy-1", "normalizer": object(), "task_files": {"task_a": Path("a")}},
            ),
            patch.object(
                checkpoint_evaluation,
                "evaluate_rollouts",
                side_effect=lambda *, model, normalizer, device, task_files, settings, pool=None, use_shared_memory=True, use_soft_reset=True, sticky_task_routing=True: [
                    {"task": "task_a", "state_index": 0, "env_seed": 1, "policy_seed": 2,
                     "success": True, "steps": 1, "exit_reason": "success"},
                    {"task": "task_a", "state_index": 1, "env_seed": 3, "policy_seed": 4,
                     "success": True, "steps": 1, "exit_reason": "success"},
                ],
            ),
        ):
            scheduled = evaluate_training_run(
                config=config,
                run_id="scheduled",
                device=torch.device("cpu"),
                tracking=None,
                tensorboard=None,
            )
            final = evaluate_training_run(
                config=final_config,
                run_id="final",
                device=torch.device("cpu"),
                tracking=None,
                tensorboard=None,
            )

        self.assertEqual(
            [item["step"] for item in scheduled["results"]["checkpoints"]],
            [1, 2],
        )
        self.assertEqual(
            [item["step"] for item in final["results"]["checkpoints"]],
            [1],
        )

    def test_auto_evaluation_budgets_before_loading_and_includes_final(self):
        config = make_config(num_steps=105)
        config["checkpoint"] = {"save_dir": "checkpoints", "save_every_n_steps": 10}
        directory = self.root / "checkpoints/budget"
        directory.mkdir(parents=True)
        for step in (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 105):
            (directory / f"step_{step:08d}.pt").touch()

        for budget, expected in [(1, [105]), (3, [30, 70, 105])]:
            config["rollout"]["num_evaluations"] = budget
            with (
                self.subTest(budget=budget),
                patch.object(checkpoint_evaluation, "PROJECT_ROOT", self.root),
                patch.object(checkpoint_evaluation, "read_checkpoint") as read,
            ):
                read.side_effect = [{"run_id": "budget", "global_step": step} for step in expected]
                paths = checkpoint_evaluation._training_run_checkpoint_paths(config=config, run_id="budget")
                self.assertEqual(paths, [directory / f"step_{step:08d}.pt" for step in expected])
                self.assertEqual(read.call_count, budget)

    def test_auto_evaluation_allows_resumed_missing_older_files(self):
        config = make_config()
        config["checkpoint"] = {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 10,
        }
        checkpoint_dir = self.root / "outputs/checkpoints/resumed"
        checkpoint_dir.mkdir(parents=True)
        for step in (20, 30):
            make_checkpoint(
                path=checkpoint_dir / f"step_{step:08d}.pt",
                step=step,
                config=config,
                run_id="resumed",
                completed=step == 30,
            )
        with (
            patch.object(checkpoint_evaluation, "PROJECT_ROOT", self.root),
            patch.object(
                checkpoint_evaluation,
                "load_policy",
                return_value={"model": "policy-1", "normalizer": object(), "task_files": {"task_a": Path("a")}},
            ),
            patch.object(
                checkpoint_evaluation,
                "evaluate_rollouts",
                side_effect=lambda *, model, normalizer, device, task_files, settings, pool=None, use_shared_memory=True, use_soft_reset=True, sticky_task_routing=True: [
                    {"task": "task_a", "state_index": 0, "env_seed": 1, "policy_seed": 2,
                     "success": True, "steps": 1, "exit_reason": "success"},
                    {"task": "task_a", "state_index": 1, "env_seed": 3, "policy_seed": 4,
                     "success": True, "steps": 1, "exit_reason": "success"},
                ],
            ),
        ):
            result = evaluate_training_run(
                config=config,
                run_id="resumed",
                device=torch.device("cpu"),
                tracking=None,
                tensorboard=None,
            )
        self.assertEqual([item["step"] for item in result["results"]["checkpoints"]], [20, 30])

    def test_auto_evaluation_rejects_wrong_run_step_or_missing_final_before_loading(self):
        config = make_config()
        config["checkpoint"] = {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 10,
        }
        base = self.root / "outputs/checkpoints"

        wrong_run_dir = base / "wrong-run"
        wrong_run_dir.mkdir(parents=True)
        make_checkpoint(path=wrong_run_dir / "step_00000010.pt", step=10, config=config, run_id="other")
        make_checkpoint(path=wrong_run_dir / "step_00000030.pt", step=30, config=config, run_id="wrong-run", completed=True)

        wrong_step_dir = base / "wrong-step"
        wrong_step_dir.mkdir(parents=True)
        make_checkpoint(path=wrong_step_dir / "step_00000010.pt", step=99, config=config, run_id="wrong-step")
        make_checkpoint(path=wrong_step_dir / "step_00000030.pt", step=30, config=config, run_id="wrong-step", completed=True)

        missing_final_dir = base / "missing-final"
        missing_final_dir.mkdir(parents=True)
        make_checkpoint(path=missing_final_dir / "step_00000010.pt", step=10, config=config, run_id="missing-final")
        make_checkpoint(path=missing_final_dir / "step_00000020.pt", step=20, config=config, run_id="missing-final")

        cases = (
            ("wrong-run", "run"),
            ("wrong-step", "global_step"),
            ("missing-final", "final"),
        )
        for run_id, pattern in cases:
            with self.subTest(run_id=run_id):
                with (
                    patch.object(checkpoint_evaluation, "PROJECT_ROOT", self.root),
                    patch.object(checkpoint_evaluation, "load_policy") as load,
                ):
                    with self.assertRaisesRegex(ValueError, pattern):
                        evaluate_training_run(
                            config=config,
                            run_id=run_id,
                            device=torch.device("cpu"),
                            tracking=None,
                            tensorboard=None,
                        )
                    load.assert_not_called()
                self.assertFalse((self.root / "outputs/evaluation" / run_id).exists())

    def test_cli_accepts_serial_checkpoint_list_and_seed_override(self):
        args = parse_args(argv=[
            "--checkpoint", "step_1.pt",
            "--checkpoint", "step_2.pt",
            "--config", "configs/baseline.yaml",
            "--output-dir", "outputs/evaluations",
            "--run-id", "eval-test",
            "--seed", "7",
        ])
        self.assertEqual(args.checkpoint, [Path("step_1.pt"), Path("step_2.pt")])
        self.assertEqual(args.config, Path("configs/baseline.yaml"))
        self.assertEqual(args.output_dir, Path("outputs/evaluations"))
        self.assertEqual(args.run_id, "eval-test")
        self.assertEqual(args.seed, 7)

    def test_p1_pool_and_shared_memory_toggles_are_wired_across_checkpoints(self):
        """Persistent workers share one RolloutPool across checkpoints; P1 and P2 toggles forward cleanly."""
        seen_pools = []
        seen_flags = []

        def load_policy(*, ckpt_path, device, vlm=None):
            return {
                "model": ckpt_path.name,
                "normalizer": object(),
                "task_files": {"task_a": Path("a.hdf5"), "task_b": Path("b.hdf5")},
            }

        def evaluate_rollouts(
            *,
            model,
            normalizer,
            device,
            task_files,
            settings,
            pool=None,
            use_shared_memory=True,
            use_soft_reset=True,
            sticky_task_routing=True):
            seen_pools.append(pool)
            seen_flags.append((use_shared_memory, use_soft_reset, sticky_task_routing))
            return fake_trials(model="policy-1", settings=settings)

        with (
            patch.object(checkpoint_evaluation, "load_policy", side_effect=load_policy),
            patch.object(checkpoint_evaluation, "evaluate_rollouts", side_effect=evaluate_rollouts),
        ):
            evaluate_checkpoints(
                checkpoint_paths=[self.ckpt1, self.ckpt2],
                config=self.config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="eval-p1-p2-on",
                log_metrics=False,
            )
            evaluate_checkpoints(
                checkpoint_paths=[self.ckpt1, self.ckpt2],
                config=self.config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="eval-p1-p2-off",
                log_metrics=False,
                persistent_workers=False,
                use_shared_memory=False,
                use_soft_reset=False,
                sticky_task_routing=False,
            )

        self.assertIsNotNone(seen_pools[0])
        self.assertIs(seen_pools[0], seen_pools[1])
        self.assertTrue(seen_pools[0].use_soft_reset)
        self.assertEqual(seen_flags[:2], [(True, True, True), (True, True, True)])
        self.assertEqual(seen_pools[2:], [None, None])
        self.assertEqual(seen_flags[2:], [(False, False, False), (False, False, False)])

    def test_reuse_vlm_passes_first_vlm_to_subsequent_checkpoints(self):
        """When reuse_vlm=True, the first checkpoint's frozen VLM is forwarded to later loads."""
        sentinel_vlm = object()
        received_vlms = []

        class FakeModel:
            def __init__(self, vlm):
                self.vlm = vlm

        def load_policy(*, ckpt_path, device, vlm=None):
            received_vlms.append(vlm)
            return {
                "model": FakeModel(vlm or sentinel_vlm),
                "normalizer": object(),
                "task_files": {"task_a": Path("a.hdf5"), "task_b": Path("b.hdf5")},
            }

        with (
            patch.object(checkpoint_evaluation, "load_policy", side_effect=load_policy),
            patch.object(
                checkpoint_evaluation,
                "evaluate_rollouts",
                side_effect=lambda *, model, normalizer, device, task_files, settings, pool=None, use_shared_memory=True, use_soft_reset=True, sticky_task_routing=True: fake_trials(
                    model="policy-1", settings=settings
                ),
            ),
        ):
            evaluate_checkpoints(
                checkpoint_paths=[self.ckpt1, self.ckpt2],
                config=self.config,
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="eval-reuse-vlm",
                log_metrics=False,
                reuse_vlm=True,
            )

        self.assertEqual(received_vlms, [None, sentinel_vlm])


if __name__ == "__main__":
    unittest.main()
