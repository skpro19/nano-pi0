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
            "tensorboard": {
                "enabled": True,
                "log_dir": str(self.root / "logs"),
                "log_every_n_steps": 1,
            },
            "checkpoint": {
                "enabled": True,
                "save_dir": str(self.root / "checkpoints"),
                "save_every_n_steps": 1,
                "save_best": True,
                "resume_from": None,
            },
        }

    def train(self, *, num_steps, resume=None):
        """Run through the same orchestration used by the CLI."""
        self.config["num_steps"] = num_steps
        self.config["checkpoint"]["resume_from"] = str(resume) if resume else None
        run_training(config=self.config, device=torch.device("cpu"))

    def latest(self):
        """Find the newest independent run in this test's temporary directory."""
        return max((self.root / "checkpoints").glob("*/latest.pt"))

    def test_changed_horizon_rejected_on_resume(self):
        """A changed horizon is incompatible even when weight shapes still match."""
        self.config["tensorboard"]["enabled"] = False
        self.train(num_steps=1)
        self.config["model"]["action_chunk_size"] = 2
        with self.assertRaisesRegex(ValueError, "checkpoint setting: model"):
            self.train(num_steps=2, resume=self.latest())

    def test_uninterrupted_matches_resumed(self):
        """Resume without refitting; match weights, Adam, metrics and future randomness."""
        self.train(num_steps=8)
        reference = torch.load(self.latest(), weights_only=True)
        self.train(num_steps=5)
        path = self.latest()
        with patch("nano_pi0.training.data.fit_normalizer", side_effect=AssertionError):
            self.train(num_steps=8, resume=path)
        result = torch.load(path, weights_only=True)
        self.assertEqual(result["global_step"], 8)
        self.assertEqual(result["batches_in_epoch"], 2)
        self.assertEqual(set(result["action_expert"]), {"1.weight", "1.bias"})
        self.assertNotIn("vlm", result)
        # The RNG payload mixes tensors with Python tuples, strings and None.
        for key in ("action_expert", "optimizer", "normalizer"):
            torch.testing.assert_close(result[key], reference[key], rtol=0, atol=0)
        actual_rng = result["rng_state"]
        expected_rng = reference["rng_state"]
        self.assertEqual(actual_rng["python"], expected_rng["python"])
        self.assertEqual(actual_rng["numpy"][0], expected_rng["numpy"][0])
        for key in ("cpu", "cuda", "loaders"):
            torch.testing.assert_close(actual_rng[key], expected_rng[key], rtol=0, atol=0)
        torch.testing.assert_close(actual_rng["numpy"][1:], expected_rng["numpy"][1:], rtol=0, atol=0)
        torch.testing.assert_close(
            result["epoch_start_generators"], reference["epoch_start_generators"], rtol=0, atol=0
        )
        for key in ("train_loss", "val_loss", "best_val_loss", "episode_split"):
            self.assertEqual(result[key], reference[key])
        run = self.root / "logs" / path.parent.name
        events = EventAccumulator(str(run / "train")).Reload()
        val = EventAccumulator(str(run / "val")).Reload()
        self.assertEqual([e.step for e in val.Scalars("step/loss")], list(range(1, 9)))
        self.assertEqual([e.step for e in events.Scalars("train/loss")], list(range(1, 9)))
        self.assertEqual([e.step for e in events.Scalars("step/loss")], list(range(1, 9)))

    def test_validation_and_save_cadences_are_independent(self):
        """Skip missing, worse and nonfinite results and branch from a historical best."""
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
        self.train(num_steps=5, resume=best)
        self.assertNotEqual(path.parent, self.latest().parent)
        self.assertEqual(torch.load(path, weights_only=True)["global_step"], 9)

    def test_rollout_selection_and_resume(self):
        """Log off-cadence rollouts and retain the first best across a resume."""
        self.config["validation"]["every_n_steps"] = 3
        self.config["checkpoint"]["save_every_n_steps"] = 5
        self.config["rollout"] = {"enabled": True, "every_n_steps": 2}
        scores = [{"success_rate": score} for score in (0.0, 0.75, 0.75, 0.5)]
        with patch("scripts.train.evaluate_rollouts", side_effect=scores):
            self.train(num_steps=2)
            path = self.latest()
            best = path.with_name("best.pt")
            self.assertEqual(torch.load(best, weights_only=True)["success_rate"], 0.0)
            self.train(num_steps=5, resume=path)
            self.train(num_steps=8, resume=path)
        self.assertEqual(torch.load(best, weights_only=True)["global_step"], 4)
        self.assertEqual(torch.load(path, weights_only=True)["best_success_rate"], 0.75)
        self.assertTrue(path.with_name("best_validation.pt").exists())
        events = EventAccumulator(str(self.root / "logs" / path.parent.name / "val")).Reload()
        curve = events.Scalars("rollout/success_rate")
        self.assertEqual([e.step for e in curve], [2, 4, 6, 8])
        self.assertEqual([e.value for e in curve], [0.0, 0.75, 0.75, 0.5])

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
        self.train(num_steps=10, resume=self.latest())
        self.assertFalse(self.latest().with_name("best.pt").exists())
        self.assertEqual(torch.load(self.latest(), weights_only=True)["global_step"], 10)

    def test_reject_old_checkpoint(self):
        """Reject even a fully populated v4 checkpoint before constructing either policy."""
        self.train(num_steps=1)
        path = self.latest()
        state = torch.load(path, weights_only=True)
        self.assertEqual(state["format_version"], 5)
        state["format_version"] = 4
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "format_version"):
            self.train(num_steps=2, resume=path)
        with patch("nano_pi0.inference.NanoPi0") as policy:
            with self.assertRaisesRegex(ValueError, "format_version"):
                load_policy(ckpt_path=path)
            policy.assert_not_called()

    def test_missing_policy_settings(self):
        """Never substitute defaults for missing v5 model or dataset settings."""
        path = self.root / "incomplete.pt"
        for key in ("model", "dataset"):
            config = self.config.copy()
            del config[key]
            torch.save({"format_version": 5, "config": config}, path)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                load_policy(ckpt_path=path)
            with self.assertRaisesRegex(ValueError, key):
                self.train(num_steps=2, resume=path)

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

    def test_incompatible_resume(self):
        """Reject a changed optimizer configuration or dataset before any new updates."""
        self.train(num_steps=1)
        path = self.latest()
        with patch.dict(self.config, learning_rate=0.1), self.assertRaisesRegex(ValueError, "learning_rate"):
            self.train(num_steps=2, resume=path)
        with patch.dict(self.config, vlm={"revision": "other"}), self.assertRaisesRegex(ValueError, "vlm.revision"):
            self.train(num_steps=2, resume=path)
        with patch.dict(self.config["dataset"], tasks=["place"]):
            with self.assertRaisesRegex(ValueError, "dataset.tasks"):
                self.train(num_steps=2, resume=path)
        changed = TinyEpisodes()
        changed.robot_states[0] += 1
        with patch("nano_pi0.training.data.LiberoSpatialDataset", return_value=changed):
            with self.assertRaisesRegex(ValueError, "dataset"):
                self.train(num_steps=2, resume=path)

    def test_failed_write_preserves_old_file(self):
        """A serialization failure cannot replace the previous recovery point."""
        path = self.root / "latest.pt"
        path.write_bytes(b"original")
        with patch("torch.save", side_effect=OSError), self.assertRaises(OSError):
            _atomic_save(state={}, path=path)
        self.assertEqual(path.read_bytes(), b"original")
        self.assertEqual(list(self.root.iterdir()), [path])
