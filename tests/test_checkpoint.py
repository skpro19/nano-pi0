"""CPU-only checkpoint coverage using tiny episodes and a stochastic expert."""

import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch import nn

from nano_pi0.inference import load_policy
from nano_pi0.training.checkpoint import _atomic_save
from nano_pi0.training.engine import train_step as engine_train_step
from nano_pi0.training.logging import log_summary as real_log_summary
from scripts.train import run_training


def _assert_nested_equal(*, case, actual, expected, path):
    """Compare checkpoint payloads recursively, including tensors and full RNG state."""
    if isinstance(expected, torch.Tensor):
        case.assertIsInstance(actual, torch.Tensor, f"{path}: expected tensor")
        case.assertEqual(actual.dtype, expected.dtype, f"{path}: dtype differs")
        case.assertEqual(tuple(actual.shape), tuple(expected.shape), f"{path}: shape differs")
        case.assertTrue(torch.equal(actual, expected), f"{path}: tensor values differ")
        return
    if isinstance(expected, dict):
        case.assertIsInstance(actual, dict, f"{path}: expected mapping")
        case.assertEqual(set(actual), set(expected), f"{path}: keys differ")
        for key in expected:
            _assert_nested_equal(
                case=case,
                actual=actual[key],
                expected=expected[key],
                path=f"{path}.{key}",
            )
        return
    if isinstance(expected, (list, tuple)):
        case.assertIs(type(actual), type(expected), f"{path}: sequence type differs")
        case.assertEqual(len(actual), len(expected), f"{path}: length differs")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _assert_nested_equal(
                case=case,
                actual=actual_item,
                expected=expected_item,
                path=f"{path}[{index}]",
            )
        return
    if isinstance(expected, float) and math.isnan(expected):
        case.assertTrue(
            isinstance(actual, float) and math.isnan(actual),
            f"{path}: expected NaN",
        )
        return
    case.assertEqual(actual, expected, f"{path}: value differs")


class TinyEpisodes:
    """Expose enough observations to exercise real splitting, batching and normalization."""

    def __init__(self, *, H=1, task_files=None):
        self.task_files = task_files
        self.episode = [f"demo_{i // 3}" for i in range(9)]
        self.episode_key = [("pick", episode) for episode in self.episode]
        self.instructions = "test"
        self.H = H
        self.actions_padded = torch.arange(18).float().reshape(9, 2)
        self.actions_offset = torch.zeros(9, dtype=torch.long)
        self.robot_states = self.actions_padded + 1
        self.cameras = {name: torch.zeros(9, 1) for name in ("agentview_rgb", "eye_in_hand_rgb")}

    def __len__(self):
        return len(self.episode)

    def __getitem__(self, index):
        return {
            "instructions": self.instructions,
            "actions": self.actions_padded[index:index + 1],
            "robot_states": self.robot_states[index],
            "is_padded": torch.zeros(1, dtype=torch.bool),
            "cameras": {name: images[index] for name, images in self.cameras.items()},
        }


class TinyPolicy(nn.Module):
    """Dropout and shuffled samples make RNG drift observable in the resulting weights."""

    def __init__(self, *, action_chunk_size, action_expert, vlm_revision=None):
        super().__init__()
        self.vlm = nn.Linear(2, 2).requires_grad_(False)
        self.vlm.model_path = "test"
        self.vlm.revision = vlm_revision or "snapshot"
        self.action_expert = nn.Sequential(nn.Dropout(0.2), nn.Linear(2, 2))
        self.action_chunk_size = action_chunk_size
        self.action_expert.nhead = action_expert["nhead"]

    def forward(self, *, noisy_actions, **kwargs):
        return self.action_expert(noisy_actions)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        """Keep all run artifacts local to the test and never load pretrained weights."""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("scripts.train.NanoPi0", TinyPolicy))
        self.enterContext(patch("nano_pi0.training.data.LiberoSpatialDataset", TinyEpisodes))
        self.config = {
            "seed": 7,
            "dataset": {"root": str(self.root), "tasks": ["pick"]},
            "model": {
                "action_chunk_size": 1,
                "action_expert": {"d_model": 2, "nhead": 1, "num_layers": 1},
            },
            "rollout": {"enabled": False},
            "learning_rate": 0.001,
            "vlm": {"revision": "snapshot"},
            "vlm_feature_cache": {
                "enabled": False,
                "directory": str(self.root / "features"),
                "shard_rows": 2,
                "gpu_resident": True,
            },
            "batch_size": 2,
            "shuffle": True,
            "drop_last": False,
            "num_workers": 0,
            "persistent_workers": False,
            "pin_memory": False,
            "validation": {"enabled": True, "fraction": 0.33, "every_n_steps": 1},
            "log_every_n_steps": 1,
            "tensorboard": {"enabled": True, "log_dir": str(self.root / "logs")},
            "wandb": {"enabled": False, "project": "nano-pi0"},
            "checkpoint": {
                "enabled": True,
                "save_dir": str(self.root / "checkpoints"),
                "save_every_n_steps": 1,
                "save_best": True,
            },
        }

    def train(self, *, num_steps, resume=None):
        """Run through the same orchestration used by the CLI."""
        self.config["num_steps"] = num_steps
        options = {"config": self.config, "device": torch.device("cpu")}
        if resume is not None:
            options["resume"] = resume
        run_training(**options)

    def latest(self):
        """Find the newest independent run in this test's temporary directory."""
        return max((self.root / "checkpoints").glob("*/latest.pt"))

    def test_native_tracking_cadence(self):
        """Batch coincident updates, preserving distinct training and validation losses."""
        self.config["wandb"]["enabled"] = True
        self.config["tensorboard"]["enabled"] = False
        self.config["log_every_n_steps"] = 3
        self.config["validation"]["every_n_steps"] = 6
        self.config["rollout"] = {"enabled": True, "every_n_steps": 2}
        trials = [{"task": "pick", "success": True}]
        with (
            patch("wandb.init") as init,
            patch("scripts.train.evaluate_rollouts", return_value=trials),
            patch("scripts.train.validate", return_value=0.25),
        ):
            self.train(num_steps=7)
        self.assertFalse((self.root / "logs").exists())
        self.assertEqual(init.call_args.kwargs["id"], self.latest().parent.name)
        self.assertEqual(init.call_args.kwargs["config"], self.config)
        self.assertEqual(init.call_args.kwargs["project"], "nano-pi0")
        run = init.return_value.__enter__.return_value
        rows = [call.args[0] for call in run.log.call_args_list]
        self.assertEqual([row["global_step"] for row in rows], [2, 3, 4, 6, 7])
        self.assertNotIn("train/loss", rows[0])
        self.assertIn("train/grad_norm", rows[1])
        self.assertIn("perf/train_steps_per_sec", rows[1])
        self.assertIn("train/loss", rows[3])
        self.assertIn("train/interval_loss", rows[3])
        self.assertEqual(rows[3]["val/interval_loss"], 0.25)
        self.assertEqual(rows[3]["rollout/pick/success_rate"], 1.0)
        self.assertNotIn("val/interval_loss", rows[4])
        run.summary.__setitem__.assert_called_once_with("best_success_step", 2)
        init.return_value.__exit__.assert_called_once_with(None, None, None)

    def test_dual_tracking_and_failure(self):
        """Both sinks see the same values, and SDK errors cannot discard a best checkpoint."""
        self.config["wandb"]["enabled"] = True
        self.config["rollout"] = {"enabled": True, "every_n_steps": 1}
        with (
            patch("wandb.init") as init,
            patch("scripts.train.evaluate_rollouts", return_value=[{"task": "pick", "success": True}]),
        ):
            run = init.return_value.__enter__.return_value
            run.log.side_effect = RuntimeError("upload failed")
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                self.train(num_steps=1)
        path = self.latest()
        self.assertTrue(path.with_name("best.pt").is_file())
        events = EventAccumulator(str(self.root / "logs" / path.parent.name / "train")).Reload()
        loss = events.Scalars("train/loss")[0].value
        self.assertAlmostEqual(loss, run.log.call_args.args[0]["train/loss"])
        self.assertIs(init.return_value.__exit__.call_args.args[0], RuntimeError)

    def test_validation_and_save_cadences_are_independent(self):
        """Save periodic files separately from the best validation score."""
        self.config["validation"]["every_n_steps"] = 2
        self.config["checkpoint"]["save_every_n_steps"] = 3
        with patch("scripts.train.validate", side_effect=[0.8, 0.4, 0.6, float("nan")]):
            self.train(num_steps=9)
        path = self.latest()
        best = path.with_name("best_validation.pt")
        self.assertFalse(path.with_name("best.pt").exists())
        self.assertEqual(torch.load(best, weights_only=True)["global_step"], 4)
        latest = torch.load(path, weights_only=True)
        self.assertEqual(latest["best_val_loss"], 0.4)
        self.assertIsNone(latest["val_loss"])

    def test_rollout_selection_and_scores(self):
        """Log off-cadence rollouts and keep the first best success rate."""
        self.config["validation"]["every_n_steps"] = 3
        self.config["checkpoint"]["save_every_n_steps"] = 5
        self.config["rollout"] = {"enabled": True, "every_n_steps": 2}
        # Four-trial records whose per-task rate hits each scheduled score.
        scores = [
            [{"task": "pick", "success": index < successes} for index in range(4)]
            for successes in (0, 3, 3, 2)
        ]
        with patch("scripts.train.evaluate_rollouts", side_effect=scores):
            self.train(num_steps=8)
        path = self.latest()
        best = path.with_name("best.pt")
        self.assertEqual(torch.load(best, weights_only=True)["global_step"], 4)
        self.assertEqual(torch.load(path, weights_only=True)["best_success_rate"], 0.75)
        self.assertTrue(path.with_name("best_validation.pt").exists())
        events = EventAccumulator(str(self.root / "logs" / path.parent.name / "val")).Reload()
        curve = events.Scalars("rollout/overall/success_rate")
        self.assertEqual([e.step for e in curve], [2, 4, 6, 8])
        self.assertEqual([e.value for e in curve], [0.0, 0.75, 0.75, 0.5])
        per_task = events.Scalars("rollout/pick/success_rate")
        self.assertEqual([e.value for e in per_task], [0.0, 0.75, 0.75, 0.5])

    def test_performance_windows_exclude_evaluation_and_checkpointing(self):
        """Measure two independent training windows and whole multi-trial evaluations."""
        self.config["log_every_n_steps"] = 2
        self.config["rollout"] = {"enabled": True, "every_n_steps": 2}
        trials = [{"task": "pick", "success": True}] * 4
        # Each row contains batch start, update done, then optional rollout bounds.
        timestamps = [
            0, 4,
            100, 104, 110, 130,
            200, 202,
            300, 302, 310, 342,
        ]
        with (
            patch("scripts.train.perf_counter", side_effect=timestamps),
            patch("scripts.train.evaluate_rollouts", return_value=trials),
        ):
            self.train(num_steps=4)
        logs = self.root / "logs" / self.latest().parent.name
        train = EventAccumulator(str(logs / "train")).Reload()
        val = EventAccumulator(str(logs / "val")).Reload()
        for stream, tag, expected in (
            (train, "perf/train_steps_per_sec", [0.25, 0.5]),
            (val, "perf/rollout_duration_sec", [20, 32]),
        ):
            events = stream.Scalars(tag)
            self.assertEqual([event.step for event in events], [2, 4])
            self.assertEqual([event.value for event in events], expected)

    def test_disabled_and_unshuffled(self):
        """No saving means no files; validation and shuffle are independently optional."""
        self.config["tensorboard"]["enabled"] = False
        self.config["checkpoint"]["enabled"] = False
        self.train(num_steps=1)
        self.assertEqual(list(self.root.iterdir()), [])
        self.config["checkpoint"]["enabled"] = True
        self.config["validation"]["enabled"] = False
        self.config["shuffle"] = False
        self.train(num_steps=5)
        self.assertFalse(self.latest().with_name("best.pt").exists())
        self.assertFalse(self.latest().with_name("best_validation.pt").exists())
        self.assertEqual(torch.load(self.latest(), weights_only=True)["global_step"], 5)

    def test_rollout_without_validation_and_resume(self):
        """Rollouts can run without offline validation and resume pending scoring."""
        self.config["validation"]["enabled"] = False
        self.config["num_steps"] = 4
        self.config["checkpoint"]["save_every_n_steps"] = 4
        self.config["rollout"] = {"enabled": True, "every_n_steps": 4}
        with patch(
            "scripts.train.evaluate_rollouts",
            side_effect=RuntimeError("rollout interrupted"),
        ):
            with self.assertRaisesRegex(RuntimeError, "rollout interrupted"):
                run_training(config=self.config, device=torch.device("cpu"))

        path = self.latest()
        pending = torch.load(path, weights_only=True)
        self.assertEqual(pending["global_step"], 4)
        self.assertTrue(pending["completed"])
        self.assertTrue(pending["rollout_pending"])
        self.assertEqual(pending["episode_split"]["validation"], [])
        self.assertEqual(
            pending["episode_split"]["train"],
            [("pick", "demo_0"), ("pick", "demo_1"), ("pick", "demo_2")],
        )

        with (
            patch(
                "scripts.train.train_step",
                side_effect=AssertionError("resume must not train past num_steps"),
            ),
            patch(
                "scripts.train.evaluate_rollouts",
                return_value=[{"task": "pick", "success": True}],
            ) as rollouts,
        ):
            run_training(
                config=self.config,
                device=torch.device("cpu"),
                resume=path,
            )
        rollouts.assert_called_once()
        self.assertNotIn("subset", rollouts.call_args.kwargs)
        self.assertEqual(
            rollouts.call_args.kwargs["task_files"],
            {"pick": self.root / "pick_demo.hdf5"},
        )
        completed = torch.load(path, weights_only=True)
        self.assertEqual(completed["global_step"], 4)
        self.assertTrue(completed["completed"])
        self.assertFalse(completed["rollout_pending"])
        self.assertEqual(completed["success_rate"], 1.0)
        self.assertEqual(completed["best_success_rate"], 1.0)
        self.assertEqual(completed["best_success_step"], 4)
        self.assertTrue(path.with_name("best.pt").is_file())
        self.assertFalse(path.with_name("best_validation.pt").exists())
        events = EventAccumulator(str(self.root / "logs" / completed["run_id"] / "val")).Reload()
        self.assertEqual(events.Scalars("rollout/overall/success_rate")[0].value, 1.0)
        self.assertNotIn("step/loss", events.Tags()["scalars"])

    def test_reject_old_checkpoint(self):
        """Reject even a fully populated old checkpoint before constructing the policy."""
        self.train(num_steps=1)
        path = self.latest()
        state = torch.load(path, weights_only=True)
        self.assertEqual(state["format_version"], 13)
        self.assertEqual(state["config"], self.config)
        for key in (
            "rng_state", "optimizer", "train_metric", "rollout_pending",
            "best_success_step",
        ):
            self.assertIn(key, state)
        for key in ("batches_in_epoch", "epoch_start_generators"):
            self.assertNotIn(key, state)
        self.assertEqual(set(state["episode_split"]), {"train", "validation", "fingerprint"})
        state["format_version"] = 11
        torch.save(state, path)
        with patch("nano_pi0.inference.NanoPi0") as policy:
            with self.assertRaisesRegex(ValueError, "format_version"):
                load_policy(ckpt_path=path)
            policy.assert_not_called()

    def test_missing_policy_settings(self):
        """Never substitute defaults for missing model or dataset settings."""
        path = self.root / "incomplete.pt"
        for key in ("model", "dataset"):
            config = self.config.copy()
            del config[key]
            torch.save({"format_version": 13, "config": config}, path)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                load_policy(ckpt_path=path)

    def test_inference_rejects_mismatched_model_identity(self):
        """Inference refuses a checkpoint trained for a different model identity."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=1)
        path = self.latest()
        state = torch.load(path, weights_only=True)
        state["model_identity"]["vlm_id"] = "other"
        torch.save(state, path)
        with patch("nano_pi0.inference.NanoPi0", TinyPolicy):
            with self.assertRaisesRegex(ValueError, "model_identity"):
                load_policy(ckpt_path=path, device=torch.device("cpu"))

    def test_missing_checkpoint_payload_is_rejected_before_model_allocation(self):
        """Inference checks required payload keys before instantiating the policy."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=1)
        path = self.latest()
        complete = torch.load(path, weights_only=True)
        for key in ("episode_split", "model_identity", "action_expert", "normalizer"):
            state = dict(complete)
            del state[key]
            torch.save(state, path)
            with patch("nano_pi0.inference.NanoPi0") as policy:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    load_policy(ckpt_path=path)
                policy.assert_not_called()
        malformed = {
            "model_identity": {},
            "normalizer": {},
            "action_expert": {},
            "episode_split": {},
        }
        for key, value in malformed.items():
            state = dict(complete)
            state[key] = value
            torch.save(state, path)
            with patch("nano_pi0.inference.NanoPi0") as policy:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    load_policy(ckpt_path=path)
                policy.assert_not_called()
        torch.save(complete, path)

    def test_inference_restores_saved_normalizer(self):
        """Inference reuses the checkpoint statistics without refitting on data."""
        # TensorBoard is unrelated to normalization and only slows this test down.
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=1)
        path = self.latest()
        saved = torch.load(path, weights_only=True)["normalizer"]
        with (
            patch("nano_pi0.inference.NanoPi0", TinyPolicy),
            patch("nano_pi0.training.data.fit_normalizer", side_effect=AssertionError),
        ):
            policy = load_policy(ckpt_path=path, device=torch.device("cpu"))
        for key, value in saved.items():
            loaded = getattr(policy["normalizer"], key)
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(loaded, value, rtol=0, atol=0)
            else:
                self.assertEqual(loaded, value)

    def test_interrupt_resume_matches_uninterrupted_run(self):
        """Resume from a mid-run checkpoint reproduces reports, scores, weights and RNG."""
        self.config["validation"] = {
            "enabled": True,
            "fraction": 0.33,
            "every_n_steps": 7,
        }
        self.config["log_every_n_steps"] = 7
        self.config["rollout"] = {"enabled": True, "every_n_steps": 30}
        self.config["checkpoint"]["save_every_n_steps"] = 50
        self.config["num_steps"] = 100
        # Keep the global validation minimum before the interruption point.
        validation_values = [
            0.1, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2,
            0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3,
        ]
        # Four-trial records whose per-task rates hit each scheduled rollout score.
        rollout_scores = [3, 1, 2]

        def run_phase(*, config, validate_queue, rollout_queue, reports, resume=None):
            def next_validation(**_):
                return validate_queue.pop(0)

            def next_trials(**_):
                successes = rollout_queue.pop(0)
                return [
                    {"task": "pick", "success": index < successes}
                    for index in range(4)
                ]

            def record_summary(*, writer, step, train_loss, val_loss):
                reports.append((step, train_loss, val_loss))
                real_log_summary(
                    writer=writer,
                    step=step,
                    train_loss=train_loss,
                    val_loss=val_loss,
                )

            options = {"config": config, "device": torch.device("cpu")}
            if resume is not None:
                options["resume"] = resume
            with (
                patch("scripts.train.validate", side_effect=next_validation),
                patch("scripts.train.evaluate_rollouts", side_effect=next_trials),
                patch("scripts.train.log_summary", new=record_summary),
            ):
                run_training(**options)

        baseline_config = copy.deepcopy(self.config)
        baseline_config["checkpoint"]["save_dir"] = str(
            self.root / "baseline" / "checkpoints"
        )
        baseline_config["tensorboard"]["log_dir"] = str(self.root / "baseline" / "logs")
        baseline_reports = []
        baseline_validate = list(validation_values)
        baseline_rollout = list(rollout_scores)
        run_phase(
            config=baseline_config,
            validate_queue=baseline_validate,
            rollout_queue=baseline_rollout,
            reports=baseline_reports,
        )
        self.assertEqual(baseline_validate, [])
        self.assertEqual(baseline_rollout, [])
        baseline_latest = next(
            Path(baseline_config["checkpoint"]["save_dir"]).glob("*/latest.pt")
        )

        interrupted_reports = []
        first_validate = list(validation_values[:7])
        first_rollout = list(rollout_scores[:1])

        def interrupt_before_step_51(*, global_step, **kwargs):
            if global_step == 50:
                raise RuntimeError("simulated interruption")
            return engine_train_step(global_step=global_step, **kwargs)

        with patch("scripts.train.train_step", new=interrupt_before_step_51):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run_phase(
                    config=self.config,
                    validate_queue=first_validate,
                    rollout_queue=first_rollout,
                    reports=interrupted_reports,
                )
        self.assertEqual(first_validate, [])
        self.assertEqual(first_rollout, [])
        self.assertEqual([row[0] for row in interrupted_reports][-1], 49)

        path = self.latest()
        pending = torch.load(path, weights_only=True)
        self.assertEqual(pending["global_step"], 50)
        self.assertFalse(pending["completed"])
        self.assertFalse(pending["rollout_pending"])
        self.assertGreater(pending["train_metric"]["count"], 0)
        self.assertEqual(pending["best_val_loss"], 0.1)
        self.assertEqual(pending["best_success_rate"], 0.75)
        self.assertEqual(pending["best_success_step"], 30)

        resumed_reports = []
        second_validate = list(validation_values[7:])
        second_rollout = list(rollout_scores[1:])
        run_phase(
            config=self.config,
            validate_queue=second_validate,
            rollout_queue=second_rollout,
            reports=resumed_reports,
            resume=path,
        )
        self.assertEqual(second_validate, [])
        self.assertEqual(second_rollout, [])
        self.assertEqual(self.latest(), path)
        self.assertEqual([row[0] for row in resumed_reports][0], 56)

        combined_reports = interrupted_reports + resumed_reports
        self.assertEqual(
            [row[0] for row in combined_reports],
            [row[0] for row in baseline_reports],
        )
        for actual, expected in zip(combined_reports, baseline_reports):
            for name, left, right in (
                ("train_loss", actual[1], expected[1]),
                ("val_loss", actual[2], expected[2]),
            ):
                if right is None:
                    self.assertIsNone(left, f"step {actual[0]} {name}")
                else:
                    self.assertAlmostEqual(
                        left,
                        right,
                        places=12,
                        msg=f"step {actual[0]} {name}",
                    )

        resumed_latest = self.latest()
        final = torch.load(resumed_latest, weights_only=True)
        self.assertEqual(final["run_id"], pending["run_id"])
        self.assertEqual(final["config"], self.config)
        self.assertEqual(final["global_step"], 100)
        self.assertTrue(final["completed"])
        self.assertEqual(
            set(final["rng_state"]),
            {"python", "numpy", "cpu", "cuda"},
        )
        self.assertIsInstance(final["rng_state"]["cuda"], list)

        compared_keys = (
            "format_version",
            "global_step",
            "action_expert",
            "optimizer",
            "normalizer",
            "rng_state",
            "train_metric",
            "best_val_loss",
            "best_success_rate",
            "best_success_step",
            "rollout_pending",
            "completed",
            "episode_split",
            "model_identity",
            "train_loss",
            "val_loss",
            "success_rate",
        )
        for name in ("latest.pt", "best_validation.pt", "best.pt"):
            baseline_state = torch.load(baseline_latest.with_name(name), weights_only=True)
            resumed_state = torch.load(resumed_latest.with_name(name), weights_only=True)
            for key in compared_keys:
                with self.subTest(file=name, key=key):
                    _assert_nested_equal(
                        case=self,
                        actual=resumed_state[key],
                        expected=baseline_state[key],
                        path=f"{name}.{key}",
                    )

    def test_pending_final_rollout_is_retried_after_crash(self):
        """Resume a completed step whose pre-rollout checkpoint never finished scoring."""
        self.config["tensorboard"]["enabled"] = False
        self.config["num_steps"] = 4
        self.config["validation"]["every_n_steps"] = 2
        self.config["checkpoint"]["save_every_n_steps"] = 4
        self.config["rollout"] = {"enabled": True, "every_n_steps": 4}
        with patch(
            "scripts.train.evaluate_rollouts",
            side_effect=RuntimeError("rollout interrupted"),
        ):
            with self.assertRaisesRegex(RuntimeError, "rollout interrupted"):
                run_training(config=self.config, device=torch.device("cpu"))
        path = self.latest()
        pending = torch.load(path, weights_only=True)
        self.assertEqual(pending["global_step"], 4)
        self.assertTrue(pending["completed"])
        self.assertTrue(pending["rollout_pending"])
        self.assertIsNone(pending["success_rate"])
        self.assertIsNone(pending["best_success_rate"])
        self.assertFalse(path.with_name("best.pt").exists())
        weights = {
            key: value.clone()
            for key, value in pending["action_expert"].items()
        }

        with (
            patch(
                "scripts.train.train_step",
                side_effect=AssertionError("resume must not train past num_steps"),
            ),
            patch(
                "scripts.train.evaluate_rollouts",
                return_value=[{"task": "pick", "success": True}],
            ) as rollouts,
        ):
            run_training(
                config=self.config,
                device=torch.device("cpu"),
                resume=path,
            )
        rollouts.assert_called_once()
        completed = torch.load(path, weights_only=True)
        self.assertEqual(completed["global_step"], 4)
        self.assertTrue(completed["completed"])
        self.assertFalse(completed["rollout_pending"])
        self.assertEqual(completed["success_rate"], 1.0)
        self.assertEqual(completed["best_success_rate"], 1.0)
        self.assertEqual(completed["best_success_step"], 4)
        for key, value in weights.items():
            self.assertTrue(
                torch.equal(completed["action_expert"][key], value),
                f"action_expert.{key} changed during rollout retry",
            )
        for key in ("optimizer", "rng_state", "train_metric"):
            with self.subTest(key=key):
                _assert_nested_equal(
                    case=self,
                    actual=completed[key],
                    expected=pending[key],
                    path=f"completed.{key}",
                )
        self.assertTrue(path.with_name("best.pt").is_file())
        best = torch.load(path.with_name("best.pt"), weights_only=True)
        self.assertEqual(best["best_success_step"], 4)
        self.assertEqual(best["best_success_rate"], 1.0)

    def test_resume_rejects_incompatible_or_completed_before_model_allocation(self):
        """Validate the checkpoint and completion state before constructing a policy."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=2)
        path = self.latest()
        complete = torch.load(path, weights_only=True)
        self.assertTrue(complete["completed"])
        self.assertFalse(complete["rollout_pending"])

        def assert_refused(*, config, checkpoint_path, pattern):
            with patch("scripts.train.NanoPi0") as policy:
                with self.assertRaisesRegex(ValueError, pattern):
                    run_training(
                        config=config,
                        device=torch.device("cpu"),
                        resume=checkpoint_path,
                    )
                policy.assert_not_called()
            self.assertEqual(
                list((self.root / "checkpoints").iterdir()),
                [path.parent],
            )

        assert_refused(
            config=self.config,
            checkpoint_path=path,
            pattern="completed",
        )

        incompatible = copy.deepcopy(self.config)
        incompatible["learning_rate"] = 0.002
        assert_refused(
            config=incompatible,
            checkpoint_path=path,
            pattern="config",
        )

        bad_path = self.root / "bad.pt"
        cases = []
        old_format = dict(complete)
        old_format["format_version"] = 10
        cases.append((old_format, "format_version"))
        missing_optimizer = dict(complete)
        del missing_optimizer["optimizer"]
        cases.append((missing_optimizer, "optimizer"))
        bad_rng = dict(complete)
        bad_rng["rng_state"] = {"python": []}
        cases.append((bad_rng, "rng_state"))
        for state, pattern in cases:
            torch.save(state, bad_path)
            with self.subTest(pattern=pattern):
                assert_refused(
                    config=self.config,
                    checkpoint_path=bad_path,
                    pattern=pattern,
                )

    def test_failed_write_preserves_old_file(self):
        """A serialization failure cannot replace the previous recovery point."""
        path = self.root / "latest.pt"
        path.write_bytes(b"original")
        with patch("torch.save", side_effect=OSError), self.assertRaises(OSError):
            _atomic_save(state={}, path=path)
        self.assertEqual(path.read_bytes(), b"original")
        self.assertEqual(list(self.root.iterdir()), [path])
