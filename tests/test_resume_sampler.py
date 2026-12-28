"""Tests for deterministic resumable training order."""

import os
import random
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset

from nano_pi0.training.data import build_data
from nano_pi0.training.sampler import ResumableShuffledSampler, prepare_train_iterator


class IndexDataset(Dataset):
    """Return frame indices so batch contents directly expose sampler order."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return index


class WorkerInfoDataset(IndexDataset):
    """Expose both frame index and worker process id."""

    def __getitem__(self, index):
        return {"index": index, "pid": os.getpid()}


class FakeTrainingDataset(IndexDataset):
    """Provide the minimum fields build_data needs outside the sampler."""

    def __init__(self, *, H=3, task_files=None):
        super().__init__(6)
        self.task_files = task_files
        self.H = H
        self.episode_key = [("pick", f"demo_{i // 3}") for i in range(6)]
        self.actions_padded = torch.arange(10, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
        self.actions_offset = torch.tensor([0, 0, 0, 2, 2, 2])
        self.robot_states = torch.arange(6, dtype=torch.float32).unsqueeze(1).repeat(1, 2)


def make_loader(
    *,
    size=11,
    seed=17,
    shuffle=True,
    batch_size=3,
    drop_last=False,
    num_workers=0,
    persistent_workers=False,
    prefetch_factor=None):
    """Build a loader using the resumable sampler."""
    dataset = IndexDataset(size)
    sampler = ResumableShuffledSampler(data_source=dataset, seed=seed, shuffle=shuffle)
    return DataLoader(
        dataset=dataset,
        sampler=sampler,
        generator=torch.Generator().manual_seed(seed),
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )


def batch_values(loader):
    """Materialize loader batches as plain nested lists."""
    return [batch.tolist() for batch in loader]


def epoch_stream(*, loader, epochs):
    """Materialize fresh loader epochs through the public iteration path."""
    return [batch for _ in range(epochs) for batch in batch_values(loader)]


class SamplerOrderTests(unittest.TestCase):
    def test_epoch_order_is_seeded_and_changes_between_epochs(self):
        """Different seeds change order, while equal seeds produce identical epochs."""
        loader_a = make_loader(seed=11)
        loader_b = make_loader(seed=11)
        loader_c = make_loader(seed=12)

        a = epoch_stream(loader=loader_a, epochs=3)
        b = epoch_stream(loader=loader_b, epochs=3)
        c = epoch_stream(loader=loader_c, epochs=3)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        batches_per_epoch = len(loader_a)
        self.assertNotEqual(a[:batches_per_epoch], a[batches_per_epoch:2 * batches_per_epoch])

    def test_resume_matches_full_epoch_stream_at_every_completed_step(self):
        """Every resume point starts at the next actual batch without skips or repeats."""
        loader = make_loader(size=11, batch_size=3, drop_last=False)
        full = epoch_stream(loader=loader, epochs=3)
        batches_per_epoch = len(loader)
        self.assertEqual(len(full), 3 * batches_per_epoch)

        for global_step in range(len(full)):
            epoch_end = (global_step // batches_per_epoch + 1) * batches_per_epoch
            expected = full[global_step:epoch_end]
            actual = batch_values(
                prepare_train_iterator(loader=loader, global_step=global_step)
            )
            with self.subTest(global_step=global_step):
                self.assertEqual(actual, expected)

    def test_epoch_boundary_resume_and_exhaustion(self):
        """Resuming at a boundary starts the next epoch, and exhausted iterators stop."""
        loader = make_loader(size=10, batch_size=4, drop_last=False)
        batches_per_epoch = len(loader)
        full = epoch_stream(loader=loader, epochs=2)

        iterator = prepare_train_iterator(
            loader=loader,
            global_step=batches_per_epoch,
        )
        remaining = batch_values(iterator)
        self.assertEqual(
            remaining,
            full[batches_per_epoch:2 * batches_per_epoch],
        )
        with self.assertRaises(StopIteration):
            next(iterator)
        self.assertEqual(
            batch_values(prepare_train_iterator(loader=loader, global_step=0)),
            batch_values(prepare_train_iterator(loader=loader, global_step=0)),
        )

    def test_drop_last_resume_does_not_include_dropped_tail(self):
        """Resume offsets align to full batches and preserve drop_last behavior."""
        loader = make_loader(size=10, batch_size=3, drop_last=True)
        batches_per_epoch = len(loader)
        self.assertEqual(batches_per_epoch, 3)
        full = epoch_stream(loader=loader, epochs=3)

        for global_step in range(len(full)):
            epoch_end = (global_step // batches_per_epoch + 1) * batches_per_epoch
            actual = batch_values(
                prepare_train_iterator(loader=loader, global_step=global_step)
            )
            self.assertEqual(actual, full[global_step:epoch_end])

    def test_unshuffled_order_is_resumable(self):
        """Sequential loaders resume in source order without shuffling."""
        loader = make_loader(
            size=7,
            seed=5,
            shuffle=False,
            batch_size=2,
            drop_last=False,
        )
        full = epoch_stream(loader=loader, epochs=2)
        self.assertEqual(full, [[0, 1], [2, 3], [4, 5], [6], [0, 1], [2, 3], [4, 5], [6]])
        self.assertEqual(
            batch_values(prepare_train_iterator(loader=loader, global_step=5)),
            [[2, 3], [4, 5], [6]],
        )


class WorkerAndRngIsolationTests(unittest.TestCase):
    def test_resume_is_unaffected_by_workers_persistence_and_prefetch(self):
        """Worker counts and prefetch depths must not alter the resumed batch sequence."""
        settings = [
            {"num_workers": 0, "persistent_workers": False, "prefetch_factor": None},
            {"num_workers": 1, "persistent_workers": False, "prefetch_factor": None},
            {"num_workers": 2, "persistent_workers": False, "prefetch_factor": 2},
            {"num_workers": 1, "persistent_workers": True, "prefetch_factor": 4},
        ]
        reference_loader = make_loader(size=11, batch_size=3, drop_last=False)
        full = epoch_stream(loader=reference_loader, epochs=2)
        batches_per_epoch = len(reference_loader)
        global_step = batches_per_epoch + 2
        epoch_end = 2 * batches_per_epoch
        expected = full[global_step:epoch_end]

        for options in settings:
            with self.subTest(**options):
                loader = make_loader(
                    size=11,
                    batch_size=3,
                    drop_last=False,
                    **options,
                )
                actual = batch_values(
                    prepare_train_iterator(loader=loader, global_step=global_step)
                )
                self.assertEqual(actual, expected)

    def test_persistent_workers_are_reused_across_prepare_calls(self):
        """Configuring the sampler in place keeps persistent workers alive across resumes."""
        with tempfile.TemporaryDirectory() as directory:
            init_log = os.path.join(directory, "worker_init.log")

            def worker_init_fn(_):
                with open(init_log, "a", encoding="utf-8") as log:
                    log.write(f"{os.getpid()}\n")

            dataset = WorkerInfoDataset(6)
            sampler = ResumableShuffledSampler(data_source=dataset, seed=17)
            loader = DataLoader(
                dataset=dataset,
                sampler=sampler,
                generator=torch.Generator().manual_seed(17),
                batch_size=2,
                num_workers=1,
                persistent_workers=True,
                prefetch_factor=2,
                worker_init_fn=worker_init_fn,
            )
            batches_per_epoch = len(loader)
            worker_pids = []
            for global_step in (0, batches_per_epoch, 2 * batches_per_epoch):
                batches = list(
                    prepare_train_iterator(loader=loader, global_step=global_step)
                )
                worker_pids.append({int(batch["pid"][0]) for batch in batches})

            self.assertEqual(worker_pids[0], worker_pids[1])
            self.assertEqual(worker_pids[1], worker_pids[2])
            self.assertEqual(len(worker_pids[0]), 1)
            with open(init_log, encoding="utf-8") as log:
                self.assertEqual(len(log.read().splitlines()), 1)

            del loader

    def test_sampling_and_resume_do_not_perturb_global_rng(self):
        """Seeded sampling must leave Python and torch global RNG state untouched."""
        torch.manual_seed(1234)
        random.seed(1234)
        torch_state = torch.get_rng_state().clone()
        python_state = random.getstate()

        loader = make_loader(size=9, seed=9, batch_size=2)
        list(loader)
        batch_values(prepare_train_iterator(loader=loader, global_step=3))

        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertEqual(python_state, random.getstate())

    def test_build_data_uses_same_resumable_sampler(self):
        """A fresh build_data loader must match prepare_train_iterator on resume."""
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
            "validation": {"enabled": False, "fraction": 0.1},
        }
        with patch("nano_pi0.training.data.LiberoSpatialDataset", FakeTrainingDataset):
            train_loader, _, _ = build_data(config)

        self.assertIsInstance(train_loader.sampler, ResumableShuffledSampler)
        full = epoch_stream(loader=train_loader, epochs=2)
        batches_per_epoch = len(train_loader)
        for global_step in (0, 1, batches_per_epoch, batches_per_epoch + 2):
            epoch_end = (global_step // batches_per_epoch + 1) * batches_per_epoch
            with self.subTest(global_step=global_step):
                self.assertEqual(
                    batch_values(
                        prepare_train_iterator(
                            loader=train_loader,
                            global_step=global_step,
                        )
                    ),
                    full[global_step:epoch_end],
                )

    def test_invalid_resume_arguments_are_rejected(self):
        """Negative or non-integer steps and incompatible loaders fail clearly."""
        loader = make_loader()
        for invalid in (-1, True, 1.5, "0"):
            with self.subTest(global_step=invalid), self.assertRaisesRegex(ValueError, "global_step"):
                prepare_train_iterator(loader=loader, global_step=invalid)

        sequential = DataLoader(IndexDataset(4), batch_size=2)
        with self.assertRaisesRegex(TypeError, "ResumableShuffledSampler"):
            prepare_train_iterator(loader=sequential, global_step=0)


if __name__ == "__main__":
    unittest.main()
