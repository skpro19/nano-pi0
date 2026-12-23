"""Prepare training datasets, loaders and normalization statistics."""

import random

import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from nano_pi0.dataset import LiberoSpatialDataset
from nano_pi0.normalizer import Normalizer


def split_episodes(*, dataset, fraction: float, seed: int):
    """Split complete demonstrations into seeded train and validation subsets."""
    episodes = list(dict.fromkeys(dataset.episode))
    if len(episodes) < 2:
        raise ValueError("Validation requires at least two episodes")

    validation_count = max(1, int(round(len(episodes) * fraction)))
    if validation_count >= len(episodes):
        raise ValueError("validation.fraction must leave at least one training episode")

    rng = random.Random(seed)
    validation_episodes = set(rng.sample(episodes, validation_count))
    train_indices = []
    validation_indices = []
    for idx, episode in enumerate(dataset.episode):
        if episode in validation_episodes:
            validation_indices.append(idx)
        else:
            train_indices.append(idx)

    return Subset(dataset, train_indices), Subset(dataset, validation_indices)


def fit_normalizer(*, dataset, sample_indices):
    """Fit normalization statistics using selected training frames only."""
    if len(sample_indices) == 0:
        raise ValueError("fit_normalizer requires at least one training sample")

    # Use each frame's ground-truth action once, without terminal chunk padding.
    action_indices = [
        idx + int(dataset.actions_offset[idx])
        for idx in sample_indices
    ]
    return Normalizer.fit(
        actions_padded=dataset.actions_padded[action_indices],
        robot_states=dataset.robot_states[sample_indices],
        is_padded=torch.zeros(len(sample_indices), dtype=torch.bool),
    )


def build_data(config):
    """Build both loaders and fit statistics on training frames only."""
    dataset = LiberoSpatialDataset()
    seed = config["seed"]
    validation = config["validation"]
    if validation["enabled"]:
        train_set, val_set = split_episodes(
            dataset=dataset,
            fraction=validation["fraction"],
            seed=seed,
        )
        train_indices = train_set.indices
    else:
        train_set, val_set = dataset, None
        train_indices = list(range(len(dataset)))

    normalizer = fit_normalizer(dataset=dataset, sample_indices=train_indices)
    shared = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": config["pin_memory"],
    }
    # Worker restarts must not advance the generator used for shuffling.
    sampler = None
    if config["shuffle"]:
        sampler = RandomSampler(train_set, generator=torch.Generator().manual_seed(seed))
    train_loader = DataLoader(
        dataset=train_set,
        sampler=sampler,
        generator=torch.Generator().manual_seed(seed),
        drop_last=config["drop_last"],
        persistent_workers=config["persistent_workers"],
        **shared,
    )
    val_loader = None
    if val_set is not None:
        # Even an unshuffled loader draws a base seed; isolate it from training RNG.
        val_loader = DataLoader(
            dataset=val_set,
            generator=torch.Generator().manual_seed(seed),
            shuffle=False,
            drop_last=False,
            persistent_workers=False,
            **shared,
        )
    return train_loader, val_loader, normalizer
