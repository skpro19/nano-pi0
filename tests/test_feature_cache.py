"""Extraction, validation and cached-loss coverage for frozen-VLM features."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from nano_pi0.action_expert import ActionExpert
from nano_pi0.constants import CAMERA_OBS_KEYS
from nano_pi0.normalizer import Normalizer
from nano_pi0.training.config import load_config
from nano_pi0.training.data import dataset_digest
from nano_pi0.training.features import (
    FeatureCache,
    extract_feature_cache,
    model_metadata,
)
from nano_pi0.training.engine import validate
from nano_pi0.training.loss import flow_matching_loss
from nano_pi0.training.resident import ResidentData
from scripts.train import run_training
from tests.test_training_settings import make_settings


class FeatureDataset(Dataset):
    """Provide four keyed samples across two tasks with distinct cameras."""

    def __init__(self, *, duplicate_key=False):
        self.H = 2
        self.task = ["alpha", "alpha", "beta", "beta"]
        self.episode = ["demo_0", "demo_0", "demo_1", "demo_1"]
        self.episode_key = list(zip(self.task, self.episode))
        self.instructions = ["pick", "pick", "place", "place"]
        self.t = torch.tensor([0, 0, 0, 1] if duplicate_key else [0, 1, 0, 1])
        # Each two-frame episode contributes length + H - 1 padded action rows.
        self.actions_padded = (
            torch.arange(6 * 7, dtype=torch.float32).reshape(6, 7).mul(0.01)
        )
        self.actions_offset = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
        self.robot_states = (
            torch.arange(len(self.task) * 9, dtype=torch.float32)
            .reshape(len(self.task), 9)
            .mul(0.01)
        )
        self.cameras = {}
        for obs_key in CAMERA_OBS_KEYS:
            frames = torch.zeros(len(self.task), 2, 2, 3, dtype=torch.uint8)
            for index in range(len(self.task)):
                frames[index].fill_(index)
            self.cameras[obs_key] = frames
        self.is_padded = torch.tensor(
            [False, False, True, False, False, True],
            dtype=torch.bool,
        )

    def __len__(self):
        return len(self.task)

    def __getitem__(self, index):
        start = index + int(self.actions_offset[index])
        return {
            "instructions": self.instructions[index],
            "actions": self.actions_padded[start: start + self.H],
            "robot_states": self.robot_states[index],
            "cameras": {
                obs_key: frames[index]
                for obs_key, frames in self.cameras.items()
            },
            "task": self.task[index],
            "episode": self.episode[index],
            "t": int(self.t[index]),
            "is_padded": self.is_padded[start: start + self.H],
        }


class FakeVLM(nn.Module):
    """Emit deterministic BF16 tokens whose visible length depends on the prompt."""

    def __init__(self, *, revision="rev-1"):
        super().__init__()
        self.model_path = "fake/vlm"
        self.revision = revision
        self.d_vlm = 4

    def forward(self, *, instructions, images):
        lengths = [3 if instruction == "pick" else 5 for instruction in instructions]
        tokens_count = max(lengths)
        batch_size = len(instructions)
        device = images[0].device
        tokens = torch.zeros(batch_size, tokens_count, self.d_vlm, dtype=torch.bfloat16, device=device)
        mask = torch.zeros(batch_size, tokens_count, dtype=torch.int64, device=device)
        for row, (instruction, length) in enumerate(zip(instructions, lengths)):
            base = 1.0 if instruction == "pick" else 2.0
            camera_signal = sum(
                float(image[row].to(torch.float32).mean().item())
                for image in images
            )
            mask[row, :length] = 1
            for token in range(length):
                for dim in range(self.d_vlm):
                    tokens[row, token, dim] = base + camera_signal + token + dim
        return tokens, mask


class FakePolicy(nn.Module):
    """Mirror NanoPi0's online path with a tiny trainable action expert."""

    def __init__(self, *, action_chunk_size, action_expert, vlm_revision=None):
        super().__init__()
        self.action_chunk_size = action_chunk_size
        self.vlm = FakeVLM(revision=vlm_revision or "rev-1")
        self.action_expert = ActionExpert(d_vlm=self.vlm.d_vlm, **action_expert)

    def encode_observations(self, *, instructions, cam_obs):
        tokens, attention_mask = self.vlm(instructions=instructions, images=cam_obs)
        tokens = tokens.to(dtype=self.action_expert.vlm_projection.weight.dtype)
        return tokens, ~attention_mask.bool()

    def forward(
        self,
        *,
        instructions,
        is_padded,
        robot_states,
        cam_obs,
        noisy_actions,
        tau):
        tokens, key_padding_mask = self.encode_observations(
            instructions=instructions,
            cam_obs=cam_obs,
        )
        return self.action_expert(
            is_padded=is_padded,
            vlm_tokens=tokens,
            vlm_key_padding_mask=key_padding_mask,
            robot_states=robot_states,
            noisy_actions=noisy_actions,
            tau=tau,
        )


def make_policy():
    return FakePolicy(
        action_chunk_size=2,
        action_expert={"d_model": 8, "nhead": 2, "num_layers": 1},
        vlm_revision="rev-1",
    )


def make_normalizer():
    return Normalizer(
        actions_mean=torch.zeros(7),
        actions_std=torch.ones(7),
        robot_states_mean=torch.zeros(9),
        robot_states_std=torch.ones(9),
    )


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dataset = FeatureDataset()
        self.model = make_policy().eval()
        self.cache_dir = self.root / "features"

    def extract(self, *, output_dir=None, batch_size=2, shard_rows=2, dataset=None):
        return extract_feature_cache(
            dataset=dataset or self.dataset,
            model=self.model,
            output_dir=output_dir or self.cache_dir,
            batch_size=batch_size,
            shard_rows=shard_rows,
            device=torch.device("cpu"),
        )

    def load(self, **overrides):
        options = {
            "directory": self.cache_dir,
            "expected_dataset_digest": dataset_digest(dataset=self.dataset),
            "expected_model": model_metadata(model=self.model),
        }
        options.update(overrides)
        return FeatureCache.load(**options)

    def test_extract_and_gather_rows_by_sample_key(self):
        """Sharded extraction preserves keys, masks and canonical row identities."""
        manifest = self.extract()
        self.assertEqual(manifest["sample_count"], 4)
        self.assertEqual(len(manifest["shards"]), 2)
        self.assertEqual(
            manifest["keys"],
            [
                ["alpha", "demo_0", 0],
                ["alpha", "demo_0", 1],
                ["beta", "demo_1", 0],
                ["beta", "demo_1", 1],
            ],
        )
        self.assertEqual(manifest["instructions"], self.dataset.instructions)
        self.assertEqual(manifest["shards"][0]["num_tokens"], 3)
        self.assertEqual(manifest["shards"][1]["num_tokens"], 5)
        cache = self.load()
        self.assertEqual(cache.identity["artifact_id"], manifest["artifact_id"])

        requested = [
            ("beta", "demo_1", 1),
            ("alpha", "demo_0", 1),
        ]
        tokens, key_padding_mask = cache.gather(
            keys=requested,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        self.assertEqual(tokens.shape, (2, 5, 4))
        for row, key in enumerate(requested):
            index = self.dataset.task.index(key[0]) + key[2]
            if key[0] == "beta":
                index = 2 + key[2]
            instruction = self.dataset.instructions[index]
            images = tuple(
                self.dataset.cameras[obs_key][index].unsqueeze(0)
                for obs_key in CAMERA_OBS_KEYS
            )
            expected_tokens, expected_mask = self.model.vlm(
                instructions=[instruction],
                images=images,
            )
            length = expected_tokens.shape[1]
            self.assertTrue(torch.equal(tokens[row, :length], expected_tokens[0]))
            self.assertTrue(torch.equal(key_padding_mask[row, :length], ~expected_mask[0].bool()))
            if length < tokens.shape[1]:
                self.assertTrue((tokens[row, length:] == 0).all())
                self.assertTrue(key_padding_mask[row, length:].all())

    def test_reject_duplicate_stale_tampered_and_partial_caches(self):
        """Invalid identities, checksums and missing files fail before training."""
        duplicate = FeatureDataset(duplicate_key=True)
        with self.assertRaisesRegex(ValueError, "Duplicate dataset sample key"):
            self.extract(dataset=duplicate, output_dir=self.root / "duplicate")

        self.extract()
        with self.assertRaisesRegex(ValueError, "different dataset"):
            self.load(expected_dataset_digest="0" * 64)
        with self.assertRaisesRegex(ValueError, "vlm_revision"):
            self.load(expected_model={
                "vlm_id": "fake/vlm",
                "vlm_revision": "other",
                "d_vlm": 4,
            })

        manifest_path = self.cache_dir / "manifest.json"
        original = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(original)
        manifest["keys"][0][0] = "changed"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "artifact_id"):
            self.load()
        manifest_path.write_text(original, encoding="utf-8")

        manifest = json.loads(original)
        manifest["extraction"]["code_version"] = 999
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "code_version"):
            self.load()
        manifest_path.write_text(original, encoding="utf-8")

        shard_path = self.cache_dir / "shard-000000.features.npy"
        payload = bytearray(shard_path.read_bytes())
        payload[-1] ^= 1
        shard_path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.load()

        manifest_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "manifest"):
            self.load()

        partial_dir = self.root / "partial"
        self.extract(output_dir=partial_dir)
        (partial_dir / "shard-000000.mask.npy").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing feature shard file"):
            FeatureCache.load(directory=partial_dir)
        (partial_dir / "manifest.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "manifest"):
            FeatureCache.load(directory=partial_dir)
        # A retry into the same directory clears only recognized unmanifested shards.
        manifest = self.extract(output_dir=partial_dir)
        self.assertEqual(manifest["sample_count"], 4)

    def test_online_and_cached_losses_and_gradients_match(self):
        """Cached features reproduce online forward values and action-expert gradients."""
        self.extract()
        cache = self.load()
        normalizer = make_normalizer()
        batch = next(iter(DataLoader(self.dataset, batch_size=3, shuffle=False)))
        online_model = copy.deepcopy(self.model)
        cached_model = copy.deepcopy(self.model)

        torch.manual_seed(123)
        online_loss, online_elements = flow_matching_loss(
            model=online_model,
            normalizer=normalizer,
            batch=batch,
            device=torch.device("cpu"),
        )
        online_loss.backward()
        torch.manual_seed(123)
        cached_loss, cached_elements = flow_matching_loss(
            model=cached_model,
            normalizer=normalizer,
            batch=batch,
            device=torch.device("cpu"),
            feature_cache=cache,
        )
        cached_loss.backward()

        self.assertEqual(online_elements, cached_elements)
        torch.testing.assert_close(cached_loss, online_loss, rtol=0, atol=1e-6)
        validation_loader = DataLoader(self.dataset, batch_size=2, shuffle=False)
        online_validation = validate(
            model=online_model,
            normalizer=normalizer,
            dataloader=validation_loader,
            device=torch.device("cpu"),
            seed=42,
        )
        cached_validation = validate(
            model=cached_model,
            normalizer=normalizer,
            dataloader=validation_loader,
            device=torch.device("cpu"),
            seed=42,
            feature_cache=cache,
        )
        torch.testing.assert_close(cached_validation, online_validation, rtol=0, atol=1e-6)

        resident = ResidentData(
            dataset=self.dataset,
            cache=cache,
            normalizer=normalizer,
            device=torch.device("cpu"),
            train_dataset=self.dataset,
            validation_dataset=self.dataset,
        )
        resident_validation = validate(
            model=cached_model,
            normalizer=normalizer,
            dataloader=resident.validation_batches(batch_size=2),
            device=torch.device("cpu"),
            seed=42,
            pre_normalized=True,
        )
        torch.testing.assert_close(resident_validation, online_validation, rtol=0, atol=1e-6)
        resident_batch = resident.train_batch(positions=[0, 2])
        self.assertEqual(resident_batch["vlm_tokens"].shape, (2, 5, 4))
        for online_parameter, cached_parameter in zip(
            online_model.action_expert.parameters(),
            cached_model.action_expert.parameters(),
        ):
            torch.testing.assert_close(
                cached_parameter.grad,
                online_parameter.grad,
                rtol=1e-5,
                atol=1e-6,
            )

    def test_verify_features_script_binds_cache_to_config(self):
        """Remote setup validation rechecks dataset digest, shards and VLM revision."""
        import yaml
        from scripts import verify_features

        self.extract()
        config = make_settings(
            dataset={"root": "unused", "tasks": ["alpha"]},
            model={
                "action_chunk_size": 2,
                "action_expert": {"d_model": 8, "nhead": 2, "num_layers": 1},
            },
            vlm={"revision": "rev-1"},
            vlm_feature_cache={
                "enabled": True,
                "directory": str(self.cache_dir),
                "shard_rows": 2,
                "gpu_resident": True,
            },
        )
        path = self.root / "verify-config.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with patch.object(verify_features, "build_dataset", return_value=self.dataset):
            verify_features.main(argv=["--config", str(path)])

        config["vlm"]["revision"] = "wrong-revision"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        with (
            patch.object(verify_features, "build_dataset", return_value=self.dataset),
            self.assertRaisesRegex(ValueError, "vlm.revision"),
        ):
            verify_features.main(argv=["--config", str(path)])

    def test_cached_training_records_feature_identity_in_checkpoint(self):
        """Training consumes the validated cache and binds the artifact to resume state."""
        self.extract()
        config = make_settings(
            num_steps=2,
            batch_size=2,
            shuffle=True,
            learning_rate=0.001,
            dataset={"root": "unused", "tasks": ["alpha"]},
            model={
                "action_chunk_size": 2,
                "action_expert": {"d_model": 8, "nhead": 2, "num_layers": 1},
            },
            vlm={"revision": "rev-1"},
            vlm_feature_cache={
                "enabled": True,
                "directory": str(self.cache_dir),
                "shard_rows": 2,
                "gpu_resident": True,
            },
            validation={"enabled": False, "fraction": 0.1, "every_n_steps": 1},
            rollout={
                "enabled": False,
                "num_evaluations": 2,
                "reuse_vlm": False,
                "trials_per_task": 2,
                "num_envs": 4,
                "batch_size": 4,
                "execute_action_steps": 1,
                "num_action_steps": 2,
                "max_env_steps": 10,
                "seed": 42,
            },
            checkpoint={
                "enabled": True,
                "save_dir": str(self.root / "checkpoints"),
                "save_every_n_steps": 1,
            },
            log_every_n_steps=1,
            tensorboard={"enabled": False, "log_dir": str(self.root / "logs")},
            wandb={"enabled": False, "project": "nano-pi0", "group": "test"},
        )
        # Validate the YAML-facing feature settings through the real loader.
        config_path = self.root / "config.yaml"
        import yaml
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        config = load_config(path=config_path)
        cache = self.load()
        with (
            patch("scripts.train.NanoPi0", side_effect=lambda **kwargs: make_policy()),
            patch(
                "nano_pi0.training.data.LiberoSpatialDataset",
                return_value=self.dataset,
            ),
        ):
            run_training(config=config, device=torch.device("cpu"))
        latest, = (self.root / "checkpoints").glob("*/latest.pt")
        state = torch.load(latest, weights_only=True)
        self.assertEqual(state["format_version"], 18)
        self.assertEqual(state["feature_identity"], cache.identity)
        self.assertEqual(state["global_step"], 2)

        state["feature_identity"]["artifact_id"] = "f" * 64
        state["completed"] = False
        state["config"]["num_steps"] = 3
        torch.save(state, latest)
        resumed_config = copy.deepcopy(config)
        resumed_config["num_steps"] = 3
        with (
            patch("scripts.train.NanoPi0", side_effect=lambda **kwargs: make_policy()),
            patch(
                "nano_pi0.training.data.LiberoSpatialDataset",
                return_value=self.dataset,
            ),
            self.assertRaisesRegex(ValueError, "Incompatible cached feature artifact"),
        ):
            run_training(
                config=resumed_config,
                device=torch.device("cpu"),
                resume=latest,
            )


if __name__ == "__main__":
    unittest.main()
