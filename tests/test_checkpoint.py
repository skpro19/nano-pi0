"""CPU-only checkpoint coverage using tiny episodes and a stochastic expert."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch import nn

from nano_pi0.inference import load_policy
from nano_pi0.training.checkpoint import _atomic_save
from scripts.train import run_training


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

    def train(self, *, num_steps):
        """Run through the same orchestration used by the CLI."""
        self.config["num_steps"] = num_steps
        run_training(config=self.config, device=torch.device("cpu"))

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

    def test_reject_old_checkpoint(self):
        """Reject even a fully populated v8 checkpoint before constructing the policy."""
        self.train(num_steps=1)
        path = self.latest()
        state = torch.load(path, weights_only=True)
        self.assertEqual(state["format_version"], 9)
        self.assertEqual(state["config"], self.config)
        for key in (
            "rng_state", "batches_in_epoch", "epoch_start_generators",
            "optimizer", "optimizer_type",
        ):
            self.assertNotIn(key, state)
        self.assertEqual(set(state["episode_split"]), {"train", "validation", "fingerprint"})
        state["format_version"] = 8
        torch.save(state, path)
        with patch("nano_pi0.inference.NanoPi0") as policy:
            with self.assertRaisesRegex(ValueError, "format_version"):
                load_policy(ckpt_path=path)
            policy.assert_not_called()

    def test_missing_policy_settings(self):
        """Never substitute defaults for missing v9 model or dataset settings."""
        path = self.root / "incomplete.pt"
        for key in ("model", "dataset"):
            config = self.config.copy()
            del config[key]
            torch.save({"format_version": 9, "config": config}, path)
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

    def test_failed_write_preserves_old_file(self):
        """A serialization failure cannot replace the previous recovery point."""
        path = self.root / "latest.pt"
        path.write_bytes(b"original")
        with patch("torch.save", side_effect=OSError), self.assertRaises(OSError):
            _atomic_save(state={}, path=path)
        self.assertEqual(path.read_bytes(), b"original")
        self.assertEqual(list(self.root.iterdir()), [path])
