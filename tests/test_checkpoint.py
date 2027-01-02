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
from scripts import train as train_script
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

    def __init__(self, *, action_chunk_size, action_expert, vlm_revision=None, vlm=None):
        super().__init__()
        if vlm is None:
            self.vlm = nn.Linear(2, 2).requires_grad_(False)
            self.vlm.model_path = "test"
            self.vlm.revision = vlm_revision or "snapshot"
        else:
            self.vlm = vlm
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
            "rollout": {
                "enabled": False,
                "num_evaluations": 2,
                "reuse_vlm": False,
                "num_action_steps": 10,
            },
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
            "wandb": {"enabled": False, "project": "nano-pi0", "group": "v0-baseline"},
            "checkpoint": {
                "enabled": True,
                "save_dir": str(self.root / "checkpoints"),
                "save_every_n_steps": 1,
            },
        }

    def train(self, *, num_steps, resume=None, config=None):
        """Run through the same orchestration used by the CLI."""
        active = config or self.config
        active["num_steps"] = num_steps
        options = {"config": active, "device": torch.device("cpu")}
        if resume is not None:
            options["resume"] = resume
        run_training(**options)

    def latest(self):
        """Find the newest independent run in this test's temporary directory."""
        return max((self.root / "checkpoints").glob("*/latest.pt"))

    def test_native_tracking_cadence_without_scoring(self):
        """Log optimizer and training-interval metrics only; no validation or rollout rows."""
        self.config["wandb"]["enabled"] = True
        self.config["tensorboard"]["enabled"] = False
        self.config["log_every_n_steps"] = 3
        self.config["checkpoint"]["save_every_n_steps"] = 3
        with patch("wandb.init") as init:
            self.train(num_steps=7)
        self.assertFalse((self.root / "logs").exists())
        self.assertEqual(init.call_args.kwargs["id"], self.latest().parent.name)
        self.assertEqual(init.call_args.kwargs["config"], self.config)
        run = init.return_value.__enter__.return_value
        rows = [call.args[0] for call in run.log.call_args_list]
        self.assertEqual([row["global_step"] for row in rows], [3, 6, 7])
        for row in rows:
            self.assertFalse(any(key.startswith(("val/", "rollout/")) for key in row))
        self.assertIn("train/loss", rows[0])
        self.assertIn("train/grad_norm", rows[0])
        self.assertIn("train/interval_loss", rows[0])
        self.assertIn("perf/train_steps_per_sec", rows[0])
        run.summary.__setitem__.assert_not_called()
        init.return_value.__exit__.assert_called_once_with(None, None, None)

    def test_periodic_snapshots_and_latest_without_best_files(self):
        """Publish immutable step snapshots plus latest.pt, never scoring files."""
        self.config["checkpoint"]["save_every_n_steps"] = 3
        self.train(num_steps=7)
        latest = self.latest()
        directory = latest.parent
        self.assertEqual(
            sorted(path.name for path in directory.iterdir()),
            [
                "latest.pt",
                "step_00000001.pt",
                "step_00000003.pt",
                "step_00000006.pt",
                "step_00000007.pt",
            ],
        )
        state = torch.load(latest, weights_only=True)
        self.assertEqual(state["format_version"], 18)
        self.assertEqual(state["global_step"], 7)
        self.assertTrue(state["completed"])
        for removed in (
            "val_loss",
            "best_val_loss",
            "success_rate",
            "best_success_rate",
            "best_success_step",
            "rollout_pending",
        ):
            self.assertNotIn(removed, state)
        self.assertTrue(math.isfinite(state["train_loss"]))
        self.assertFalse(torch.load(directory / "step_00000003.pt", weights_only=True)["completed"])
        self.assertEqual(
            torch.load(directory / "step_00000006.pt", weights_only=True)["global_step"],
            6,
        )

    def test_dual_tracking_and_failure_preserves_checkpoint(self):
        """Both sinks see training values, and W&B failure cannot discard the checkpoint."""
        self.config["wandb"]["enabled"] = True
        with patch("wandb.init") as init:
            run = init.return_value.__enter__.return_value
            run.log.side_effect = RuntimeError("upload failed")
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                self.train(num_steps=1)
        path = self.latest()
        self.assertTrue(path.is_file())
        self.assertFalse(path.with_name("best.pt").exists())
        events = EventAccumulator(str(self.root / "logs" / path.parent.name / "train")).Reload()
        loss = events.Scalars("train/loss")[0].value
        self.assertAlmostEqual(loss, run.log.call_args.args[0]["train/loss"])
        self.assertIs(init.return_value.__exit__.call_args.args[0], RuntimeError)

    def test_post_training_uses_verified_checkpoints_and_open_writers(self):
        """Score once after the last save and keep the model checkpoint on evaluation failure."""
        self.config["rollout"]["enabled"] = True
        self.config["wandb"]["enabled"] = True
        with (
            patch.dict("os.environ", NANO_PI0_BACKUP_STATE=str(self.root)),
            patch("wandb.init") as init,
            patch("scripts.train.wait_for_training_backup") as barrier,
            patch("scripts.train.evaluate_training_run") as evaluate,
        ):
            def check_evaluation(*, config, run_id, device, tracking, tensorboard):
                barrier.assert_called_once_with(directory=self.root, run_id=run_id)
                self.assertEqual(self.latest().parent.name, run_id)
                self.assertTrue((self.latest().parent / "step_00000003.pt").is_file())
                self.assertIsNotNone(tensorboard)
                self.assertIs(tracking.run, init.return_value.__enter__.return_value)
                raise RuntimeError("evaluation failed")

            evaluate.side_effect = check_evaluation
            with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
                self.train(num_steps=3)
            evaluate.assert_called_once()
            init.assert_called_once()
        self.assertTrue(torch.load(self.latest(), weights_only=True)["completed"])

    def test_training_never_runs_validation_or_rollouts(self):
        """Scoring settings remain inert during training."""
        self.assertFalse(hasattr(train_script, "validate"))
        self.assertFalse(hasattr(train_script, "evaluate_rollouts"))
        with (
            patch(
                "nano_pi0.training.engine.validate",
                side_effect=AssertionError("validation must not run"),
            ),
            patch(
                "nano_pi0.training.rollout.evaluate_rollouts",
                side_effect=AssertionError("rollouts must not run"),
            ),
        ):
            self.train(num_steps=3)
        state = torch.load(self.latest(), weights_only=True)
        self.assertEqual(state["global_step"], 3)
        self.assertNotIn("val_loss", state)

    def test_performance_windows_log_training_speed_only(self):
        """Training speed is recorded without evaluation timing streams."""
        self.config["log_every_n_steps"] = 1
        self.config["checkpoint"]["save_every_n_steps"] = 1
        timestamps = [0, 4, 100, 108]
        with patch("scripts.train.perf_counter", side_effect=timestamps):
            self.train(num_steps=2)
        logs = self.root / "logs" / self.latest().parent.name
        train = EventAccumulator(str(logs / "train")).Reload()
        self.assertFalse((logs / "val").exists())
        events = train.Scalars("perf/train_steps_per_sec")
        self.assertEqual([event.step for event in events], [1, 2])
        self.assertEqual([event.value for event in events], [0.25, 0.125])

    def test_disabled_and_unshuffled(self):
        """No saving means no files; shuffle remains independently optional."""
        self.config["tensorboard"]["enabled"] = False
        self.config["checkpoint"]["enabled"] = False
        self.train(num_steps=1)
        self.assertEqual(list(self.root.iterdir()), [])
        self.config["checkpoint"]["enabled"] = True
        self.config["checkpoint"]["save_every_n_steps"] = 2
        self.config["shuffle"] = False
        self.train(num_steps=5)
        latest = self.latest()
        self.assertEqual(torch.load(latest, weights_only=True)["global_step"], 5)
        names = sorted(path.name for path in latest.parent.iterdir())
        self.assertEqual(
            names,
            [
                "latest.pt",
                "step_00000001.pt",
                "step_00000002.pt",
                "step_00000004.pt",
                "step_00000005.pt",
            ],
        )

    def test_reject_old_checkpoint(self):
        """Reject even a fully populated old checkpoint before constructing the policy."""
        self.train(num_steps=1)
        path = self.latest()
        state = torch.load(path, weights_only=True)
        self.assertEqual(state["format_version"], 18)
        self.assertEqual(state["config"], self.config)
        for key in (
            "rng_state", "optimizer", "train_metric", "train_loss",
            "pending_metrics", "completed", "feature_identity",
        ):
            self.assertIn(key, state)
        for key in ("batches_in_epoch", "epoch_start_generators", "rollout_pending"):
            self.assertNotIn(key, state)
        self.assertEqual(set(state["episode_split"]), {"train", "validation", "fingerprint"})
        state["format_version"] = 16
        torch.save(state, path)
        with patch("nano_pi0.inference.NanoPi0") as policy:
            with self.assertRaisesRegex(ValueError, "format_version"):
                load_policy(ckpt_path=path)
            policy.assert_not_called()

    def test_checkpoint_requires_valid_refinement_steps(self):
        """Reject missing or invalid refinement counts before model allocation."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=1)
        path = self.latest()
        complete = torch.load(path, weights_only=True)
        for value in (None, True, 0, -1, 1.5, "10"):
            state = copy.deepcopy(complete)
            state["config"]["rollout"]["num_action_steps"] = value
            torch.save(state, path)
            with self.subTest(value=value), patch("nano_pi0.inference.NanoPi0") as policy:
                with self.assertRaisesRegex(ValueError, "rollout.num_action_steps"):
                    load_policy(ckpt_path=path)
                policy.assert_not_called()
        state = copy.deepcopy(complete)
        del state["config"]["rollout"]["num_action_steps"]
        torch.save(state, path)
        with patch("nano_pi0.inference.NanoPi0") as policy:
            with self.assertRaisesRegex(ValueError, "rollout.num_action_steps"):
                load_policy(ckpt_path=path)
            policy.assert_not_called()

    def test_missing_policy_settings(self):
        """Never substitute defaults for missing model or dataset settings."""
        path = self.root / "incomplete.pt"
        for key in ("model", "dataset"):
            config = self.config.copy()
            del config[key]
            torch.save({"format_version": 18, "config": config}, path)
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

    def test_load_policy_reuses_matching_vlm_and_rejects_mismatch(self):
        """load_policy forwards a compatible frozen VLM and rejects mismatched identity early."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=1)
        path = self.latest()
        saved_identity = torch.load(path, weights_only=True)["model_identity"]

        class StubVlm(torch.nn.Module):
            def __init__(self, *, model_path, revision):
                super().__init__()
                self.model_path = model_path
                self.revision = revision
                self.d_vlm = 8

        matching_vlm = StubVlm(
            model_path=saved_identity["vlm_id"],
            revision=saved_identity["vlm_revision"],
        )
        mismatched_vlm = StubVlm(
            model_path=saved_identity["vlm_id"],
            revision="0" * 40,
        )

        class ReusingTinyPolicy(TinyPolicy):
            def __init__(self, *, vlm=None, **kwargs):
                super().__init__(**kwargs)
                if vlm is not None:
                    self.vlm = vlm

        with patch("nano_pi0.inference.NanoPi0", ReusingTinyPolicy):
            policy = load_policy(ckpt_path=path, device=torch.device("cpu"), vlm=matching_vlm)
        self.assertIs(policy["model"].vlm, matching_vlm)

        with patch("nano_pi0.inference.NanoPi0") as policy_cls:
            with self.assertRaisesRegex(ValueError, "reused VLM"):
                load_policy(ckpt_path=path, device=torch.device("cpu"), vlm=mismatched_vlm)
            policy_cls.assert_not_called()

    def test_missing_checkpoint_payload_is_rejected_before_model_allocation(self):
        """Inference checks required payload keys before instantiating the policy."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=1)
        path = self.latest()
        complete = torch.load(path, weights_only=True)
        for key in (
            "episode_split", "model_identity", "action_expert", "normalizer", "feature_identity",
        ):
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
            "feature_identity": {},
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
        """Resume from a mid-run checkpoint reproduces weights, metrics and RNG."""
        self.config["tensorboard"]["enabled"] = False
        self.config["checkpoint"]["save_every_n_steps"] = 4
        self.config["num_steps"] = 12
        baseline_config = copy.deepcopy(self.config)
        baseline_config["checkpoint"]["save_dir"] = str(self.root / "baseline")
        self.train(num_steps=12, config=baseline_config)
        baseline_latest = next((self.root / "baseline").glob("*/latest.pt"))

        def interrupt_at_eight(*, global_step, **kwargs):
            if global_step == 8:
                raise RuntimeError("simulated interruption")
            return engine_train_step(global_step=global_step, **kwargs)

        with patch("scripts.train.train_step", new=interrupt_at_eight):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                self.train(num_steps=12)
        interrupted = self.latest()
        pending = torch.load(interrupted, weights_only=True)
        self.assertEqual(pending["global_step"], 8)
        self.assertFalse(pending["completed"])

        self.train(num_steps=12, resume=interrupted)
        resumed = self.latest()
        self.assertEqual(resumed, interrupted)
        baseline_state = torch.load(baseline_latest, weights_only=True)
        resumed_state = torch.load(resumed, weights_only=True)
        compared = (
            "format_version", "global_step", "action_expert", "optimizer",
            "normalizer", "rng_state", "train_metric", "episode_split",
            "model_identity", "feature_identity", "train_loss", "completed",
            "pending_metrics",
        )
        for key in compared:
            with self.subTest(key=key):
                _assert_nested_equal(
                    case=self,
                    actual=resumed_state[key],
                    expected=baseline_state[key],
                    path=key,
                )

    def test_resume_rejects_incompatible_or_completed_before_model_allocation(self):
        """Validate the checkpoint and completion state before constructing a policy."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=2)
        path = self.latest()
        complete = torch.load(path, weights_only=True)
        self.assertTrue(complete["completed"])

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

        assert_refused(config=self.config, checkpoint_path=path, pattern="completed")

        incompatible = copy.deepcopy(self.config)
        incompatible["learning_rate"] = 0.002
        assert_refused(config=incompatible, checkpoint_path=path, pattern="config")

        bad_path = self.root / "bad.pt"
        cases = []
        old_format = dict(complete)
        old_format["format_version"] = 16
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


if __name__ == "__main__":
    unittest.main()
