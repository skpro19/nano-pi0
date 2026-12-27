"""Prepare training datasets, loaders and normalization statistics."""

import hashlib
import random

import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from nano_pi0.dataset import LiberoSpatialDataset
from nano_pi0.normalizer import Normalizer
from nano_pi0.training.config import dataset_paths


def split_episodes(*, dataset, fraction: float, seed: int):
    """Split each task's complete demonstrations into seeded train and validation subsets."""
    # Group task-qualified episode keys in first-seen order before splitting.
    episodes_by_task = {}
    for task, episode in dict.fromkeys(dataset.episode_key):
        episodes_by_task.setdefault(task, []).append((task, episode))

    validation_episodes = set()
    for task, episodes in episodes_by_task.items():
        if len(episodes) < 2:
            raise ValueError(f"Validation requires at least two episodes for task {task}")

        validation_count = max(1, int(round(len(episodes) * fraction)))
        if validation_count >= len(episodes):
            raise ValueError(
                f"validation.fraction must leave at least one training episode for task {task}"
            )

        # Seed each task from its own name so other tasks cannot shift this split.
        rng = random.Random(f"{seed}:{task}")
        validation_episodes.update(rng.sample(episodes, validation_count))
    return _partition(dataset=dataset, validation_episodes=validation_episodes)


def _partition(*, dataset, validation_episodes):
    """Preserve source frame order when rebuilding either subset."""
    train_indices = []
    validation_indices = []
    for idx, episode in enumerate(dataset.episode_key):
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


def episode_split(*, train_loader, val_loader):
    """Record episode assignments and fingerprint the loaded data once per run."""
    if val_loader is None:
        dataset = train_loader.dataset
        validation_ids = []
    else:
        dataset = train_loader.dataset.dataset
        validation_ids = list(dict.fromkeys(dataset.episode_key[i] for i in val_loader.dataset.indices))
    validation_set = set(validation_ids)
    train_ids = [key for key in dict.fromkeys(dataset.episode_key) if key not in validation_set]

    # Include ordering, camera contents and chunk layout, not just generic demo IDs.
    digest = hashlib.sha256()
    digest.update(repr((dataset.episode_key, dataset.instructions, dataset.H)).encode())
    for tensor in (dataset.actions_padded, dataset.robot_states, *dataset.cameras.values()):
        digest.update(tensor.numpy())
    return {"train": train_ids, "validation": validation_ids, "fingerprint": digest.hexdigest()}


def loader_generators(*, train_loader, val_loader):
    """Expose independent shuffle and worker seed streams for checkpointing."""
    generators = {"train": train_loader.generator}
    if isinstance(train_loader.sampler, RandomSampler):
        generators["sampler"] = train_loader.sampler.generator
    if val_loader is not None:
        generators["validation"] = val_loader.generator
    return generators


def build_data(config, *, checkpoint=None):
    """Build loaders with either a new split and fit or the saved preprocessing."""
    dataset = LiberoSpatialDataset(
        H=config["model"]["action_chunk_size"],
        task_files=dataset_paths(config["dataset"]),
    )
    seed = config["seed"]
    validation = config["validation"]
    if validation["enabled"]:
        if checkpoint is None:
            train_set, val_set = split_episodes(
                dataset=dataset,
                fraction=validation["fraction"],
                seed=seed,
            )
        else:
            train_set, val_set = _partition(
                dataset=dataset,
                validation_episodes=set(checkpoint["episode_split"]["validation"]),
            )
        train_indices = train_set.indices
    else:
        train_set, val_set = dataset, None
        train_indices = list(range(len(dataset)))

    if checkpoint is None:
        normalizer = fit_normalizer(dataset=dataset, sample_indices=train_indices)
    else:
        normalizer = Normalizer.from_state_dict(checkpoint["normalizer"])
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
