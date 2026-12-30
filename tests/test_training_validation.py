from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

from nano_pi0.training.config import CONFIG_PATH, PROJECT_ROOT, load_config
from nano_pi0.training.data import build_data, fit_normalizer, split_episodes
from nano_pi0.training.engine import train_one_epoch, validate
from nano_pi0.training.loss import flow_matching_loss
from nano_pi0.training.metrics import EpochMSE


class FakeEpisodeDataset:
    """Provide repeated frame indices for deterministic episode splitting."""

    def __init__(self):
        self.episode = [
            "demo_0", "demo_0", "demo_1", "demo_1",
            "demo_2", "demo_2", "demo_3", "demo_3",
        ]
        # Scheduler identity pairs each demo with its task.
        self.episode_key = [("pick", episode) for episode in self.episode]

    def __len__(self):
        return len(self.episode)


class FakeStatsDataset:
    """Provide padded actions and offsets for normalizer isolation tests."""

    def __init__(self):
        self.actions_padded = torch.tensor([
            [0.0, 0.0],
            [2.0, 2.0],
            [100.0, 100.0],
            [10.0, 10.0],
            [12.0, 12.0],
            [200.0, 200.0],
        ])
        self.actions_offset = torch.tensor([0, 0, 1, 1])
        self.robot_states = torch.tensor([
            [0.0, 0.0],
            [2.0, 2.0],
            [10.0, 10.0],
            [12.0, 12.0],
        ])


class FakeTrainingDataset:
    """Provide two mini episodes with padding rows for build_data() tests."""

    def __init__(self, *, H=3, task_files=None):
        self.task_files = task_files
        self.H = H
        self.episode = [
            "demo_0", "demo_0", "demo_0",
            "demo_1", "demo_1", "demo_1",
        ]
        self.episode_key = [("pick", episode) for episode in self.episode]
        self.actions_padded = torch.tensor([
            [0.0, 0.0],
            [2.0, 2.0],
            [4.0, 4.0],
            [1000.0, 1000.0],
            [1000.0, 1000.0],
            [10.0, 10.0],
            [12.0, 12.0],
            [14.0, 14.0],
            [1000.0, 1000.0],
            [1000.0, 1000.0],
        ])
        self.actions_offset = torch.tensor([0, 0, 0, 2, 2, 2])
        self.robot_states = torch.tensor([
            [0.0, 0.0],
            [2.0, 2.0],
            [4.0, 4.0],
            [10.0, 10.0],
            [12.0, 12.0],
            [14.0, 14.0],
        ])

    def __len__(self):
        return len(self.episode)

    def __getitem__(self, idx):
        return idx


class IdentityNormalizer:
    def normalize(self, *, actions_padded, robot_states):
        return actions_padded, robot_states


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_expert = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.action_expert.weight.fill_(0.25)

    def forward(self, *, noisy_actions, **kwargs):
        return self.action_expert(noisy_actions)


def make_batch(*, padded_action_value=0.0):
    """Build a minimal batch with padded action positions."""
    actions = torch.tensor([
        [
            [1.0, 1.0],
            [2.0, 2.0],
            [padded_action_value, padded_action_value],
        ],
        [
            [3.0, 3.0],
            [padded_action_value, padded_action_value],
            [padded_action_value, padded_action_value],
        ],
    ])
    return {
        "instructions": ["demo_0", "demo_0"],
        "actions": actions,
        "robot_states": torch.ones(2, 9),
        "cameras": {
            "agentview_rgb": torch.zeros(2, 1, 1, 1),
            "eye_in_hand_rgb": torch.zeros(2, 1, 1, 1),
        },
        "is_padded": torch.tensor([
            [False, False, True],
            [False, True, True],
        ]),
    }


class SplitEpisodesTests(unittest.TestCase):
    def test_split_is_seeded_and_disjoint(self):
        """Check the episode split is repeatable, complete, and leakage-free."""
        dataset = FakeEpisodeDataset()

        train_a, val_a = split_episodes(
            dataset=dataset,
            fraction=0.25,
            seed=7,
        )
        train_b, val_b = split_episodes(
            dataset=dataset,
            fraction=0.25,
            seed=7,
        )

        self.assertEqual(train_a.indices, train_b.indices)
        self.assertEqual(val_a.indices, val_b.indices)
        self.assertTrue(set(train_a.indices).isdisjoint(val_a.indices))
        self.assertEqual(
            sorted(train_a.indices + val_a.indices),
            list(range(len(dataset))),
        )

        validation_episodes = {dataset.episode_key[idx] for idx in val_a.indices}
        self.assertEqual(len(validation_episodes), 1)
        for idx in train_a.indices:
            self.assertNotIn(dataset.episode_key[idx], validation_episodes)

    def test_every_task_keeps_train_and_validation_demos(self):
        """Uneven task sizes must not leave a task entirely in one subset."""
        dataset = FakeEpisodeDataset()
        dataset.episode_key = (
            [("pick", f"demo_{i // 2}") for i in range(16)]
            + [("place", f"demo_{i // 2}") for i in range(4)]
        )
        dataset.episode = [episode for _, episode in dataset.episode_key]

        train_a, val_a = split_episodes(dataset=dataset, fraction=0.1, seed=7)
        train_b, val_b = split_episodes(dataset=dataset, fraction=0.1, seed=7)
        self.assertEqual(train_a.indices, train_b.indices)
        self.assertEqual(val_a.indices, val_b.indices)

        def keys(subset):
            return {dataset.episode_key[idx] for idx in subset.indices}

        self.assertEqual(keys(train_a) & keys(val_a), set())
        self.assertEqual(keys(train_a) | keys(val_a), set(dataset.episode_key))
        for task, expected_validation in (("pick", 1), ("place", 1)):
            train_demos = [key for key in keys(train_a) if key[0] == task]
            validation_demos = [key for key in keys(val_a) if key[0] == task]
            self.assertTrue(train_demos)
            self.assertEqual(len(validation_demos), expected_validation)

    def test_adding_a_task_does_not_reseed_existing_split(self):
        """Each task draws from a seed stream keyed by its own name."""
        base = FakeEpisodeDataset()
        base.episode_key = [("pick", f"demo_{i // 2}") for i in range(16)]
        base.episode = [episode for _, episode in base.episode_key]
        _, val_base = split_episodes(dataset=base, fraction=0.25, seed=7)

        combined = FakeEpisodeDataset()
        combined.episode_key = (
            base.episode_key
            + [("place", f"demo_{i // 2}") for i in range(8)]
        )
        combined.episode = [episode for _, episode in combined.episode_key]
        _, val_combined = split_episodes(dataset=combined, fraction=0.25, seed=7)

        pick_base = {base.episode_key[i] for i in val_base.indices}
        pick_combined = {
            combined.episode_key[i]
            for i in val_combined.indices
            if combined.episode_key[i][0] == "pick"
        }
        self.assertEqual(pick_base, pick_combined)

    def test_task_with_too_few_demos_is_rejected(self):
        """A task with one demo or no training demo left cannot be split."""
        dataset = FakeEpisodeDataset()
        dataset.episode_key = (
            [("pick", f"demo_{i // 2}") for i in range(16)]
            + [("place", "demo_0"), ("place", "demo_0")]
        )
        dataset.episode = [episode for _, episode in dataset.episode_key]
        with self.assertRaisesRegex(ValueError, "place"):
            split_episodes(dataset=dataset, fraction=0.1, seed=7)

        dataset.episode_key = [("pick", f"demo_{i // 2}") for i in range(16)]
        dataset.episode = [episode for _, episode in dataset.episode_key]
        with self.assertRaisesRegex(ValueError, "training episode"):
            split_episodes(dataset=dataset, fraction=0.95, seed=7)


class FitNormalizerTests(unittest.TestCase):
    def test_statistics_use_only_selected_samples_and_real_actions(self):
        """Check normalization excludes validation frames and chunk padding."""
        dataset = FakeStatsDataset()

        train_normalizer = fit_normalizer(
            dataset=dataset,
            sample_indices=[0, 1],
        )
        validation_normalizer = fit_normalizer(
            dataset=dataset,
            sample_indices=[2, 3],
        )

        self.assertTrue(torch.allclose(
            train_normalizer.actions_mean,
            torch.tensor([1.0, 1.0]),
        ))
        self.assertTrue(torch.allclose(
            train_normalizer.robot_states_mean,
            torch.tensor([1.0, 1.0]),
        ))
        self.assertTrue(torch.allclose(
            validation_normalizer.actions_mean,
            torch.tensor([11.0, 11.0]),
        ))

    def test_empty_sample_indices_are_rejected(self):
        """Normalization cannot be fit without any training frames."""
        with self.assertRaisesRegex(ValueError, "at least one"):
            fit_normalizer(
                dataset=FakeStatsDataset(),
                sample_indices=[],
            )


class BuildDataTests(unittest.TestCase):
    def test_validation_loader_preserves_training_rng(self):
        """Validation iteration must not change the next training shuffle."""
        config = {
            "dataset": {"root": "datasets/test", "tasks": ["pick"]},
            "model": {"action_chunk_size": 3},
            "batch_size": 2,
            "shuffle": True,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": False,
            "persistent_workers": False,
            "seed": 42,
            "validation": {"enabled": True, "fraction": 0.5},
        }
        with patch("nano_pi0.training.data.LiberoSpatialDataset", FakeTrainingDataset):
            train_loader, val_loader, _ = build_data(config)

        self.assertEqual(val_loader.dataset.dataset.task_files["pick"].name, "pick_demo.hdf5")
        self.assertIsNot(train_loader.generator, val_loader.generator)
        train_generator_state = train_loader.generator.get_state()
        before = torch.get_rng_state()
        for _ in range(2):
            indices = torch.cat(list(val_loader)).tolist()
            self.assertEqual(indices, val_loader.dataset.indices)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(
            train_generator_state,
            train_loader.generator.get_state(),
        ))

    def test_training_shuffle_is_seeded_and_repeatable(self):
        """Persistent workers must not change the shuffle across epochs."""
        config = {
            "dataset": {"root": "datasets/test", "tasks": ["pick"]},
            "model": {"action_chunk_size": 3},
            "batch_size": 2,
            "shuffle": True,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": False,
            "persistent_workers": False,
            "seed": 42,
            "validation": {"enabled": True, "fraction": 0.5},
        }
        with patch("nano_pi0.training.data.LiberoSpatialDataset", FakeTrainingDataset):
            train_a, _, _ = build_data(config)
            train_b, _, _ = build_data({**config, "num_workers": 1, "persistent_workers": True})

        self.assertEqual(train_a.sampler.epoch, 0)
        for _ in range(3):
            order_a = torch.cat(list(train_a)).tolist()
            order_b = torch.cat(list(train_b)).tolist()
            self.assertEqual(order_a, order_b)

    def test_disabled_validation_uses_the_full_dataset(self):
        """Check the no-validation path keeps every frame and all loaders."""
        dataset = FakeTrainingDataset()
        config = {
            "dataset": {"root": "datasets/test", "tasks": ["pick"]},
            "model": {"action_chunk_size": 3},
            "batch_size": 2,
            "shuffle": False,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": False,
            "persistent_workers": False,
            "seed": 42,
            "validation": {
                "enabled": False,
                "fraction": 0.1,
                "every_n_steps": 1,
            },
        }
        with patch(
            "nano_pi0.training.data.LiberoSpatialDataset",
            return_value=dataset,
        ):
            train_loader, val_loader, normalizer = build_data(config)

        self.assertIs(train_loader.dataset, dataset)
        self.assertEqual(len(train_loader.dataset), len(dataset))
        self.assertIsNone(val_loader)
        self.assertTrue(torch.allclose(
            normalizer.actions_mean,
            torch.tensor([7.0, 7.0]),
        ))
        self.assertTrue(torch.allclose(
            normalizer.robot_states_mean,
            torch.tensor([7.0, 7.0]),
        ))


class RolloutConfigValidationTests(unittest.TestCase):
    def base_settings(self):
        return yaml.safe_load(CONFIG_PATH.read_text())

    def load_mapping(self, settings):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.yaml"
            path.write_text(yaml.safe_dump(settings))
            return load_config(path=path)

    def test_rollouts_do_not_require_offline_validation(self):
        """Enabled rollouts are valid when the offline validation split is disabled."""
        settings = self.base_settings()
        settings["validation"]["enabled"] = False
        settings["rollout"]["enabled"] = True
        config = self.load_mapping(settings)
        self.assertFalse(config["validation"]["enabled"])
        self.assertTrue(config["rollout"]["enabled"])

    def test_enabled_trials_per_task_is_capped_at_fifty(self):
        """Reject an enabled rollout above the trial cap, allowing unlimited disabled trials."""
        settings = self.base_settings()
        settings["rollout"]["enabled"] = True
        settings["rollout"]["trials_per_task"] = 50
        self.assertEqual(self.load_mapping(settings)["rollout"]["trials_per_task"], 50)

        settings["rollout"]["trials_per_task"] = 51
        with self.assertRaisesRegex(ValueError, "trials_per_task"):
            self.load_mapping(settings)

        settings["rollout"]["enabled"] = False
        self.assertEqual(self.load_mapping(settings)["rollout"]["trials_per_task"], 51)

    def test_production_and_smoke_configs_disable_validation_and_bound_rollouts(self):
        """Only the main Vast preset opts into post-training evaluation here."""
        expected = {
            "train.yaml": (220, 10, 20, 10, False),
            "vast-train.yaml": (220, 10, 10, 10, True),
            "vast-train-single-task.yaml": (220, 10, 20, 10, False),
        }
        for filename, (
            max_env_steps,
            trials_per_task,
            execute_action_steps,
            num_action_steps,
            rollout_enabled,
        ) in expected.items():
            with self.subTest(filename=filename):
                config = load_config(path=PROJECT_ROOT / "configs" / filename)
                self.assertFalse(config["validation"]["enabled"])
                self.assertEqual(config["rollout"]["enabled"], rollout_enabled)
                self.assertEqual(config["rollout"]["max_env_steps"], max_env_steps)
                self.assertEqual(config["rollout"]["trials_per_task"], trials_per_task)
                self.assertEqual(config["rollout"]["execute_action_steps"], execute_action_steps)
                self.assertEqual(config["rollout"]["num_action_steps"], num_action_steps)


class EpochMSETests(unittest.TestCase):
    def test_unequal_batch_weights(self):
        """A short batch must not count as much as a full batch."""
        metric = EpochMSE(torch.device("cpu"))
        metric.update(loss=torch.tensor(1.0), elements=70)
        metric.update(loss=torch.tensor(4.0), elements=14)
        self.assertAlmostEqual(metric.mean(), 1.5)

    def test_empty_metric_raises(self):
        """An epoch without valid targets should not divide by zero."""
        metric = EpochMSE(torch.device("cpu"))
        with self.assertRaises(ValueError):
            metric.mean()


class FlowMatchingLossTests(unittest.TestCase):
    def test_empty_valid_mask_raises(self):
        """A fully padded batch should fail with a clear error."""
        batch = make_batch()
        batch["is_padded"] = torch.ones_like(batch["is_padded"])
        with self.assertRaises(ValueError):
            flow_matching_loss(
                model=FakeModel(),
                normalizer=IdentityNormalizer(),
                batch=batch,
                device=torch.device("cpu"),
            )


class TrainOneEpochTests(unittest.TestCase):
    def test_global_step_continues_across_epochs(self):
        """Check two epochs advance the update counter without resetting."""
        model = FakeModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batch = make_batch()

        loss_a, step_a = train_one_epoch(
            model=model,
            optimizer=optimizer,
            normalizer=IdentityNormalizer(),
            dataloader=[batch],
            device=torch.device("cpu"),
            global_step=0,
            writer=None,
            log_interval=1,
        )
        loss_b, step_b = train_one_epoch(
            model=model,
            optimizer=optimizer,
            normalizer=IdentityNormalizer(),
            dataloader=[batch],
            device=torch.device("cpu"),
            global_step=step_a,
            writer=None,
            log_interval=1,
        )

        self.assertTrue(torch.isfinite(torch.tensor(loss_a)))
        self.assertTrue(torch.isfinite(torch.tensor(loss_b)))
        self.assertEqual(step_a, 1)
        self.assertEqual(step_b, 2)


class ValidateTests(unittest.TestCase):
    def test_validation_is_deterministic_and_does_not_update_model(self):
        """Check fixed validation inputs repeat loss without touching gradients."""
        model = FakeModel()
        weights_before = [
            param.detach().clone()
            for param in model.parameters()
        ]
        batch = make_batch()

        loss_a = validate(
            model=model,
            normalizer=IdentityNormalizer(),
            dataloader=[batch],
            device=torch.device("cpu"),
            seed=123,
        )
        loss_b = validate(
            model=model,
            normalizer=IdentityNormalizer(),
            dataloader=[batch],
            device=torch.device("cpu"),
            seed=123,
        )

        self.assertTrue(torch.isfinite(torch.tensor(loss_a)))
        self.assertEqual(loss_a, loss_b)
        self.assertFalse(model.training)
        for before, param in zip(weights_before, model.parameters(), strict=True):
            self.assertTrue(torch.equal(before, param.detach()))
            self.assertIsNone(param.grad)

    def test_padded_actions_do_not_affect_validation_loss(self):
        """Check validation loss ignores values at padded action positions."""
        model = FakeModel()

        loss_with_zeros = validate(
            model=model,
            normalizer=IdentityNormalizer(),
            dataloader=[make_batch(padded_action_value=0.0)],
            device=torch.device("cpu"),
            seed=123,
        )
        loss_with_large_padding = validate(
            model=model,
            normalizer=IdentityNormalizer(),
            dataloader=[make_batch(padded_action_value=1000.0)],
            device=torch.device("cpu"),
            seed=123,
        )

        self.assertAlmostEqual(loss_with_zeros, loss_with_large_padding)


if __name__ == "__main__":
    unittest.main()
