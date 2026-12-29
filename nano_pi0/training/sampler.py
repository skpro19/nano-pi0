"""Deterministic epoch-shuffled sampling and resumable batch iteration."""

import torch
from torch.utils.data import BatchSampler, DataLoader, Sampler


class ResumableShuffledSampler(Sampler[int]):
    """Yield seeded per-epoch orders and support starting at a frame offset."""

    def __init__(
        self,
        *,
        data_source,
        seed: int,
        shuffle: bool = True,
        epoch: int = 0,
        start_index: int = 0):
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if type(start_index) is not int or start_index < 0:
            raise ValueError("start_index must be a non-negative integer")
        self.data_source = data_source
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = epoch
        self.start_index = start_index

    def __len__(self):
        return len(self.data_source)

    def __iter__(self):
        epoch = self.epoch
        start_index = self.start_index
        self.epoch += 1
        self.start_index = 0
        size = len(self.data_source)
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(size, generator=generator).tolist()
        else:
            order = list(range(size))
        return iter(order[start_index:])


def prepare_index_batches(
    *,
    sampler: ResumableShuffledSampler,
    batch_size: int,
    drop_last: bool,
    global_step: int):
    """Yield resumable index batches without constructing tensor batches on CPU."""
    if not isinstance(sampler, ResumableShuffledSampler):
        raise TypeError("sampler must be ResumableShuffledSampler")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(drop_last, bool):
        raise ValueError("drop_last must be a boolean")
    if type(global_step) is not int or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    size = len(sampler)
    batches_per_epoch = (
        size // batch_size
        if drop_last
        else (size + batch_size - 1) // batch_size
    )
    if batches_per_epoch == 0:
        raise ValueError("Training sampler contains no batches")
    epoch, batch_index = divmod(global_step, batches_per_epoch)
    # Reuse the existing sampler so epoch order and resume offsets stay identical.
    sampler.epoch = epoch
    sampler.start_index = batch_index * batch_size
    return iter(BatchSampler(sampler, batch_size=batch_size, drop_last=drop_last))


def prepare_train_iterator(*, loader: DataLoader, global_step: int):
    """Return an iterator over the current epoch from the next uncompleted batch."""
    if type(global_step) is not int or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    sampler = loader.sampler
    if not isinstance(sampler, ResumableShuffledSampler):
        raise TypeError("loader must use ResumableShuffledSampler")
    if not isinstance(loader.batch_sampler, BatchSampler) or loader.batch_size is None:
        raise ValueError("prepare_train_iterator requires a loader with automatic batching")
    batches_per_epoch = len(loader)
    if batches_per_epoch == 0:
        raise ValueError("Training loader contains no batches")

    epoch, batch_index = divmod(global_step, batches_per_epoch)
    # Configure the existing sampler so persistent DataLoader workers are reused.
    sampler.epoch = epoch
    sampler.start_index = batch_index * loader.batch_size
    return iter(loader)
