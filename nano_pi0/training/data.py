"""Prepare training datasets, loaders and normalization statistics."""

import hashlib
import random

import torch
from torch.utils.data import DataLoader, Subset

from nano_pi0.dataset import LiberoSpatialDataset
from nano_pi0.normalizer import Normalizer
from nano_pi0.training.config import dataset_paths
from nano_pi0.training.sampler import ResumableShuffledSampler, prepare_train_iterator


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


def dataset_digest(*, dataset):
    """Fingerprint ordering, frame keys, instructions, camera contents and chunk layout."""
    digest = hashlib.sha256()
    digest.update(repr((dataset.episode_key, dataset.instructions, dataset.H)).encode())
    tensors = [dataset.actions_padded, dataset.robot_states, *dataset.cameras.values()]
    for name in ("t", "actions_offset"):
        if hasattr(dataset, name):
            tensors.append(getattr(dataset, name))
    for tensor in tensors:
        digest.update(tensor.numpy())
    return digest.hexdigest()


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
    return {"train": train_ids, "validation": validation_ids, "fingerprint": dataset_digest(dataset=dataset)}


def build_dataset(config):
    """Build the configured multi-task dataset with the training action horizon."""
    return LiberoSpatialDataset(
        H=config["model"]["action_chunk_size"],
        task_files=dataset_paths(config["dataset"]),
    )


def build_data(config):
    """Build loaders with a fresh split and normalization fitted on its train frames."""
    dataset = build_dataset(config)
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
    # Per-epoch orders depend only on seed and epoch, never on worker restarts.
    sampler = ResumableShuffledSampler(
        data_source=train_set,
        seed=seed,
        shuffle=config["shuffle"],
    )
    train_loader = DataLoader(
        dataset=train_set,
        sampler=sampler,
        generator=torch.Generator().manual_seed(seed),
        drop_last=config["drop_last"],
        persistent_workers=config["persistent_workers"],
        **shared,
    )
    # An empty loader would otherwise spin forever without advancing global_step.
    if len(train_loader) == 0:
        raise ValueError(
            "Training loader contains no batches; check batch_size, drop_last and validation fraction"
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
