"""GPU-resident static training tensors gathered by the resumable sampler."""

import torch
from torch.utils.data import Subset


def _dataset_keys(*, dataset) -> list[tuple[str, str, int]]:
    """Read stable per-row identities from the source dataset."""
    if not all(hasattr(dataset, name) for name in ("task", "episode", "t")):
        raise ValueError("Dataset must expose task, episode and frame t metadata")
    t_values = dataset.t.tolist() if torch.is_tensor(dataset.t) else list(dataset.t)
    return [
        (str(dataset.task[index]), str(dataset.episode[index]), int(t_values[index]))
        for index in range(len(dataset))
    ]


def _original_indices(*, dataset) -> list[int]:
    """Return source row numbers for a full dataset or a Subset view."""
    if isinstance(dataset, Subset):
        return list(dataset.indices)
    return list(range(len(dataset)))


class ResidentData:
    """Hold normalized states, actions, masks and cached VLM tokens on one device."""

    def __init__(
        self,
        *,
        dataset,
        cache,
        normalizer,
        device: torch.device,
        train_dataset,
        validation_dataset=None):
        """Materialize static tensors once and map split positions to cache rows."""
        self.device = device
        keys = _dataset_keys(dataset=dataset)
        cache_rows = cache.rows_for_keys(keys=keys)
        full_rows = torch.tensor(cache_rows, dtype=torch.long)

        starts = torch.arange(len(dataset), dtype=torch.long) + dataset.actions_offset.to(
            dtype=torch.long
        )
        chunk_offsets = torch.arange(dataset.H, dtype=torch.long)
        action_indices = starts[:, None] + chunk_offsets[None, :]
        raw_actions = dataset.actions_padded[action_indices]
        raw_padded = dataset.is_padded[action_indices]
        actions = normalizer.normalize_actions(actions_padded=raw_actions).to(device)
        states = normalizer.normalize_robot_states(
            robot_states=dataset.robot_states
        ).to(device)
        padded = raw_padded.to(device=device, dtype=torch.bool)

        estimate = cache.resident_bytes_estimate() + sum(
            tensor.numel() * tensor.element_size()
            for tensor in (actions, states, padded)
        )
        if device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info(device)
            if estimate > free_bytes:
                raise MemoryError(
                    f"GPU-resident training data needs about {estimate / 1024**3:.2f} GiB "
                    f"but only {free_bytes / 1024**3:.2f} GiB is free on {device}"
                )

        features, visible = cache.materialize(device=device)
        self.features = features
        self.visible = visible
        self.actions = actions
        self.states = states
        self.padded = padded
        train_indices = torch.tensor(
            _original_indices(dataset=train_dataset),
            dtype=torch.long,
        )
        self.train_rows = full_rows[train_indices]
        if validation_dataset is None:
            self.validation_rows = None
        else:
            validation_indices = torch.tensor(
                _original_indices(dataset=validation_dataset),
                dtype=torch.long,
            )
            self.validation_rows = full_rows[validation_indices]

    def _gather_rows(self, *, rows: torch.Tensor) -> dict:
        """Return one batch of pre-normalized tensors and cached VLM masks."""
        return {
            "vlm_tokens": self.features[rows],
            "vlm_key_padding_mask": ~self.visible[rows],
            "robot_states": self.states[rows],
            "actions": self.actions[rows],
            "is_padded": self.padded[rows],
        }

    def train_batch(self, *, positions) -> dict:
        """Gather a training batch from sampler positions in the training split."""
        if torch.is_tensor(positions):
            position_tensor = positions.to(dtype=torch.long).reshape(-1)
            if position_tensor.numel() == 0:
                raise ValueError("Cannot gather an empty training batch")
        else:
            position_list = list(positions)
            if not position_list:
                raise ValueError("Cannot gather an empty training batch")
            position_tensor = torch.tensor(position_list, dtype=torch.long)
        rows = self.train_rows[position_tensor].to(self.device)
        return self._gather_rows(rows=rows)

    def validation_batches(self, *, batch_size: int):
        """Yield validation batches in the same sequential Subset order as a loader."""
        if self.validation_rows is None:
            raise ValueError("Validation split is not available for GPU-resident data")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for start in range(0, len(self.validation_rows), batch_size):
            rows = self.validation_rows[start: start + batch_size].to(self.device)
            yield self._gather_rows(rows=rows)
