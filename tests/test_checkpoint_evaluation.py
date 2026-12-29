"""Serial checkpoint evaluation, durable records and metrics logging coverage."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from nano_pi0 import checkpoint_evaluation
from nano_pi0.checkpoint_evaluation import evaluate_checkpoints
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


def make_config(*, seed=42, tensorboard_enabled=False, log_dir="/tmp/tb", wandb_enabled=False):
    return {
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
            "every_n_steps": 200,
            "trials_per_task": 2,
            "width": 4,
            "batch_size": 4,
            "max_env_steps": 20,
            "execute_action_steps": 10,
            "seed": seed,
        },
        "validation": {"enabled": True, "fraction": 0.1, "every_n_steps": 200},
        "checkpoint": {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 1,
        },
        "tensorboard": {"enabled": tensorboard_enabled, "log_dir": log_dir},
        "wandb": {"enabled": wandb_enabled, "project": "nano-pi0"},
    }


def make_checkpoint(*, path: Path, step: int, config=None, model_identity=None):
    state = {
        "format_version": 14,
        "run_id": "train-run",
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
        "completed": False,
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
        self.ckpt1 = make_checkpoint(path=self.root / "step_00000010.pt", step=10)
        self.ckpt2 = make_checkpoint(path=self.root / "step_00000020.pt", step=20)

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

        def evaluate_rollouts(*, model, normalizer, device, task_files, settings):
            events.append(("eval", model))
            return fake_trials(model=model, settings=settings)

        with (
            patch.object(checkpoint_evaluation, "load_policy", side_effect=load_policy),
            patch.object(checkpoint_evaluation, "evaluate_rollouts", side_effect=evaluate_rollouts),
        ):
            result = evaluate_checkpoints(
                checkpoint_paths=[self.ckpt1, self.ckpt2],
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
        lines = (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 8)
        self.assertIn("checkpoint_sha256", lines[0])
        self.assertIn("evaluation_run_id", lines[0])
        self.assertEqual(len(checkpoints[0]["sha256"]), 64)

    def test_protocol_mismatch_rejects_before_policy_load(self):
        mismatched = make_checkpoint(
            path=self.root / "other.pt",
            step=30,
            config=make_config(seed=99),
        )
        with patch.object(checkpoint_evaluation, "load_policy") as load:
            with self.assertRaisesRegex(ValueError, "protocol"):
                evaluate_checkpoints(
                    checkpoint_paths=[self.ckpt1, mismatched],
                    output_dir=self.root / "evaluations",
                    device=torch.device("cpu"),
                    run_id="rejected",
                )
            load.assert_not_called()
        self.assertFalse((self.root / "evaluations/rejected").exists())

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
                side_effect=lambda *, model, normalizer, device, task_files, settings: [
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
                side_effect=lambda *, model, normalizer, device, task_files, settings: fake_trials(
                    model=model, settings=settings
                ),
            ),
            patch("wandb.init") as init,
        ):
            init.return_value.__enter__.return_value = fake_run
            evaluate_checkpoints(
                checkpoint_paths=[first, second],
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
                output_dir=self.root / "evaluations",
                device=torch.device("cpu"),
                run_id="existing",
            )

    def test_cli_accepts_serial_checkpoint_list_and_seed_override(self):
        args = parse_args(argv=[
            "--checkpoint", "step_1.pt",
            "--checkpoint", "step_2.pt",
            "--output-dir", "outputs/evaluations",
            "--run-id", "eval-test",
            "--seed", "7",
        ])
        self.assertEqual(args.checkpoint, [Path("step_1.pt"), Path("step_2.pt")])
        self.assertEqual(args.output_dir, Path("outputs/evaluations"))
        self.assertEqual(args.run_id, "eval-test")
        self.assertEqual(args.seed, 7)


if __name__ == "__main__":
    unittest.main()
