"""Offline checks for checkpoint pinning, verification and input compatibility."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from nano_pi0.benchmarking import inputs


def _config():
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
        "log_every_n_steps": 10,
        "tensorboard": {"enabled": False, "log_dir": "outputs/tensorboard"},
        "wandb": {"enabled": True, "project": "nano-pi0", "group": "benchmark"},
        "validation": {"enabled": True, "fraction": 0.1, "every_n_steps": 200},
        "rollout": {
            "enabled": True,
            "num_evaluations": 20,
            "reuse_vlm": False,
            "trials_per_task": 10,
            "max_env_steps": 300,
            "execute_action_steps": 20,
            "num_action_steps": 10,
            "seed": 42,
        },
    }


def _checkpoint(*, shift=0.0, success_rate=0.475, step=9200, run_id="run"):
    expert = {
        "decoder.weight": torch.arange(4, dtype=torch.float32).reshape(2, 2) + shift,
        "decoder.bias": torch.ones(2) + shift,
    }
    return {
        "format_version": 18,
        "run_id": run_id,
        "global_step": step,
        "val_loss": 0.47,
        "success_rate": success_rate,
        "best_val_loss": 0.47,
        "best_success_rate": success_rate,
        "best_success_step": step if success_rate is not None else None,
        "rollout_pending": False,
        "config": _config(),
        "episode_split": {
            "train": [["task_a", "demo_0"]],
            "validation": [["task_a", "demo_1"], ["task_b", "demo_2"]],
            "fingerprint": "split-fingerprint",
        },
        "model_identity": {
            "vlm_id": "vlm",
            "vlm_revision": "rev",
            "expert": "ActionExpert",
            "heads": 2,
        },
        "feature_identity": None,
        "action_expert": expert,
        "optimizer": {"state": {}, "param_groups": [{"lr": 0.001}]},
        "normalizer": {
            "actions_mean": torch.zeros(7),
            "actions_std": torch.ones(7),
            "robot_states_mean": torch.zeros(8),
            "robot_states_std": torch.ones(8),
            "eps": 1e-8,
        },
        "train_metric": {"total": torch.zeros((), dtype=torch.float64), "count": 0},
        "rng_state": {
            "python": (3, (0,) * 625, None),
            "numpy": ("MT19937", torch.zeros(624, dtype=torch.uint32), 0, 0, 0.0),
            "cpu": torch.zeros(16, dtype=torch.uint8),
            "cuda": [],
        },
    }


class CheckpointInputTests(unittest.TestCase):
    def _write(self, *, root, name, state):
        path = Path(root) / name
        torch.save(state, path)
        return path

    def test_fingerprint_is_expert_bytes_in_saved_order(self):
        state = _checkpoint()
        expected = hashlib.sha256(
            b"".join(tensor.contiguous().numpy().tobytes() for tensor in state["action_expert"].values())
        ).hexdigest()[: inputs.FINGERPRINT_LENGTH]
        self.assertEqual(inputs.action_expert_fingerprint(state=state), expected)
        reordered = dict(reversed(list(state["action_expert"].items())))
        self.assertNotEqual(
            inputs.action_expert_fingerprint(state={**state, "action_expert": reordered}),
            expected,
        )
        self.assertNotEqual(
            inputs.action_expert_fingerprint(state=_checkpoint(shift=1.0)),
            expected,
        )

    def test_inspect_preserves_missing_scores_and_provenance(self):
        with TemporaryDirectory() as root:
            path = self._write(root=root, name="best_validation.pt",
                               state=_checkpoint(success_rate=None, step=9800))
            record = inputs.inspect_checkpoint(path=path)
        self.assertIsNone(record["success_rate"])
        self.assertEqual(record["global_step"], 9800)
        self.assertEqual(record["run_id"], "run")
        self.assertEqual(record["validation_episodes"],
                         [["task_a", "demo_1"], ["task_b", "demo_2"]])
        self.assertEqual(record["validation_start_count"], 2)
        self.assertEqual(len(record["sha256"]), 64)
        json.dumps(record, allow_nan=False)

    def test_inspect_rejects_older_format_before_schema_use(self):
        state = _checkpoint()
        state["format_version"] = 9
        with TemporaryDirectory() as root:
            path = self._write(root=root, name="old.pt", state=state)
            with self.assertRaisesRegex(ValueError, "Unsupported checkpoint format"):
                inputs.inspect_checkpoint(path=path)

    def test_pin_and_verify_round_trip_and_tamper_detection(self):
        with TemporaryDirectory() as root:
            first = self._write(root=root, name="best.pt", state=_checkpoint())
            second = self._write(root=root, name="latest.pt",
                                 state=_checkpoint(shift=2.0, step=10000, success_rate=None))
            manifest = inputs.build_manifest(
                entries={"best": first, "latest": second},
                run_id="run",
                code_revision="abc123",
            )
            self.assertTrue(manifest["unique_experts"])
            self.assertEqual(len(manifest["notes"]), 1)
            manifest_path = Path(root) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            verification = inputs.verify_manifest(
                manifest_path=manifest_path,
                directory=root,
                expected_run_id="run",
            )
            self.assertTrue(verification["compatibility"]["compatible"])
            inputs.require_compatible(verification=verification)
            self.assertEqual(
                verification["compatibility"]["provenance"]["steps"],
                {"best": 9200, "latest": 10000},
            )

            torch.save(_checkpoint(shift=5.0), second)
            with self.assertRaisesRegex(ValueError, "sha256"):
                inputs.verify_manifest(manifest_path=manifest_path, directory=root)

    def test_verify_rejects_manifest_field_edit(self):
        with TemporaryDirectory() as root:
            path = self._write(root=root, name="best.pt", state=_checkpoint())
            manifest = inputs.build_manifest(entries={"best": path}, code_revision="abc")
            manifest["objects"][0]["global_step"] = 1
            manifest_path = Path(root) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "global_step"):
                inputs.verify_manifest(manifest_path=manifest_path, directory=root)

    def test_compatibility_detects_settings_and_split_changes(self):
        # Inspect two real files so compatibility compares read records.
        with TemporaryDirectory() as root:
            first = self._write(root=root, name="best.pt", state=_checkpoint())
            second = self._write(root=root, name="latest.pt",
                                 state=_checkpoint(shift=1.0, step=10000))
            verified = []
            for name, path in (("best", first), ("latest", second)):
                verified.append({"name": name, **inputs.inspect_checkpoint(path=path)})
            compatible = inputs.compare_checkpoints(records=verified)
            self.assertTrue(compatible["compatible"])

            changed = _checkpoint(shift=1.0, step=10000)
            changed["config"]["rollout"]["seed"] = 99
            changed["episode_split"]["validation"] = [["task_a", "demo_9"], ["task_b", "demo_2"]]
            changed["episode_split"]["fingerprint"] = "other-split-fingerprint"
            tampered = self._write(root=root, name="changed.pt", state=changed)
            differing = [
                verified[0],
                {"name": "changed", **inputs.inspect_checkpoint(path=tampered)},
            ]
            report = inputs.compare_checkpoints(records=differing)
            self.assertFalse(report["compatible"])
            self.assertIn("rollout", report["inconsistent_fields"])
            self.assertIn("validation_episodes", report["inconsistent_fields"])
            self.assertIn("split_fingerprint", report["inconsistent_fields"])

    def test_duplicate_expert_weights_are_incompatible(self):
        with TemporaryDirectory() as root:
            first = self._write(root=root, name="best.pt", state=_checkpoint(step=9200))
            second = self._write(root=root, name="latest.pt", state=_checkpoint(step=10000))
            records = []
            for name, path in (("best", first), ("latest", second)):
                records.append({"name": name, **inputs.inspect_checkpoint(path=path)})
            report = inputs.compare_checkpoints(records=records)
            self.assertFalse(report["compatible"])
            self.assertIn("distinct_experts", report["inconsistent_fields"])
            manifest = inputs.build_manifest(entries={"best": first, "latest": second})
            self.assertFalse(manifest["unique_experts"])

    def test_verify_enforces_declared_run_without_expected_argument(self):
        with TemporaryDirectory() as root:
            path = self._write(root=root, name="best.pt", state=_checkpoint())
            manifest = inputs.build_manifest(entries={"best": path})
            manifest["run_id"] = "other-run"
            manifest_path = Path(root) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "belongs to run run"):
                inputs.verify_manifest(manifest_path=manifest_path, directory=root)

    def test_pin_rejects_wrong_run(self):
        with TemporaryDirectory() as root:
            path = self._write(root=root, name="best.pt", state=_checkpoint())
            with self.assertRaisesRegex(ValueError, "expected other"):
                inputs.build_manifest(entries={"best": path}, run_id="other")

    def test_require_compatible_raises_for_incompatible_report(self):
        verification = {
            "compatibility": {
                "compatible": False,
                "inconsistent_fields": ["rollout", "normalizer_sha256"],
            }
        }
        with self.assertRaisesRegex(ValueError, "rollout"):
            inputs.require_compatible(verification=verification)


if __name__ == "__main__":
    unittest.main()
