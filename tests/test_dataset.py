"""Multi-task dataset loading and action chunk boundary coverage."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from nano_pi0.constants import CAMERA_OBS_KEYS, ROBOT_STATE_OBS_KEY
from nano_pi0.dataset import LiberoSpatialDataset
from nano_pi0.training.data import build_data, episode_split, fit_normalizer


def write_task_file(
    *,
    path: Path,
    instruction: str,
    episode_lengths: list[int],
    action_offset: float = 0.0,
    state_offset: float = 0.0):
    """Create a small LIBERO-shaped HDF5 file with one instruction for the whole task."""
    with h5py.File(path, "w") as file:
        data = file.create_group("data")
        data.attrs["problem_info"] = json.dumps({"language_instruction": instruction})
        for index, length in enumerate(episode_lengths):
            demo = data.create_group(f"demo_{index}")
            # One extra record: actions drop the first step and observations drop the last.
            demo["actions"] = (
                np.arange((length + 1) * 7, dtype=np.float32).reshape(length + 1, 7)
                + action_offset
            )
            demo[ROBOT_STATE_OBS_KEY] = (
                np.arange((length + 1) * 9, dtype=np.float32).reshape(length + 1, 9)
                + state_offset
            )
            obs = demo.create_group("obs")
            for obs_key in CAMERA_OBS_KEYS:
                obs[obs_key] = np.zeros((length + 1, 4, 4, 3), dtype=np.uint8)
    return path


class MultiTaskDatasetTests(unittest.TestCase):
    def setUp(self):
        """Build two task files whose demo names and frame values overlap."""
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.H = 3
        self.task_files = {
            "first": write_task_file(
                path=self.root / "first_demo.hdf5",
                instruction="pick up the bowl",
                episode_lengths=[2, 3],
            ),
            "second": write_task_file(
                path=self.root / "second_demo.hdf5",
                instruction="place the bowl on the plate",
                episode_lengths=[2, 3],
            ),
        }
        self.dataset = LiberoSpatialDataset(H=self.H, task_files=self.task_files)
        self.stored_actions = {}
        for task, path in self.task_files.items():
            with h5py.File(path, "r") as file:
                data = file["data"]
                self.stored_actions[task] = {
                    key: data[f"{key}/actions"][1:].astype(np.float32)
                    for key in data.keys()
                }

    def test_each_task_loads_its_own_instruction_and_episode_key(self):
        """Keep instruction, task and demo together even when demo_0 repeats across files."""
        self.assertEqual(len(self.dataset), 10)
        self.assertEqual(self.dataset.task[:5], ["first"] * 5)
        self.assertEqual(self.dataset.task[5:], ["second"] * 5)
        self.assertEqual(self.dataset.instructions[:5], ["pick up the bowl"] * 5)
        self.assertEqual(self.dataset.instructions[5:], ["place the bowl on the plate"] * 5)
        self.assertEqual(
            set(self.dataset.episode_key),
            {
                ("first", "demo_0"), ("first", "demo_1"),
                ("second", "demo_0"), ("second", "demo_1"),
            },
        )

    def test_chunks_never_cross_episode_or_file_boundaries(self):
        """A chunk near an episode end must read padding, not the next episode or task."""
        for idx in range(len(self.dataset)):
            item = self.dataset[idx]
            start, end = next(
                (start, end) for start, end in self.dataset.cum_size if start <= idx < end
            )
            remaining = end - idx
            task, episode = self.dataset.episode_key[idx]

            # Real frames must match the source file's action for the same task and demo.
            stored = self.stored_actions[task][episode]
            expected = torch.from_numpy(stored[self.dataset.t[idx]: self.dataset.t[idx] + remaining])
            self.assertTrue(torch.equal(item["actions"][:remaining], expected))
            self.assertTrue(torch.equal(item["actions"][0], expected[0]))

            # Frames past the episode end are zero padding starting at the episode boundary.
            if remaining < self.H:
                self.assertTrue(item["is_padded"][remaining:].all())
                self.assertTrue(item["is_padded"][:remaining].eq(False).all())
                self.assertTrue((item["actions"][remaining:] == 0).all())
            else:
                self.assertTrue(item["is_padded"].eq(False).all())

    def test_batch_holds_both_tasks(self):
        """Inspect one batch spanning the two task files end to end."""
        loader = DataLoader(self.dataset, batch_size=len(self.dataset), shuffle=False)
        batch = next(iter(loader))
        self.assertEqual(set(batch["task"]), {"first", "second"})
        self.assertEqual(batch["actions"].shape, (len(self.dataset), self.H, 7))
        self.assertEqual(batch["is_padded"].shape, (len(self.dataset), self.H))
        self.assertEqual(
            batch["instructions"][0], "pick up the bowl"
        )
        self.assertEqual(
            batch["instructions"][-1], "place the bowl on the plate"
        )

    def test_invalid_arguments_fail(self):
        """Reject empty task mappings and non-positive chunk sizes."""
        with self.assertRaisesRegex(ValueError, "task_files"):
            LiberoSpatialDataset(H=self.H, task_files={})
        with self.assertRaisesRegex(ValueError, "H"):
            LiberoSpatialDataset(H=0, task_files=self.task_files)
        with self.assertRaisesRegex(ValueError, "task name"):
            LiberoSpatialDataset(H=self.H, task_files={" ": self.task_files["first"]})

    def test_task_with_no_usable_demonstrations_fails(self):
        """Every configured task must contribute at least one usable sample."""
        with TemporaryDirectory() as directory:
            empty = write_task_file(
                path=Path(directory) / "empty_demo.hdf5",
                instruction="empty",
                episode_lengths=[0],
            )
            with self.assertRaisesRegex(ValueError, "Task 'empty' contains no demonstrations"):
                LiberoSpatialDataset(
                    H=self.H,
                    task_files={"first": self.task_files["first"], "empty": empty},
                )


class MultiTaskNormalizerTests(unittest.TestCase):
    def setUp(self):
        """Build two tasks with distinct action and state ranges."""
        directory = self.enterContext(TemporaryDirectory())
        root = Path(directory)
        self.dataset = LiberoSpatialDataset(
            H=2,
            task_files={
                "first": write_task_file(
                    path=root / "first_demo.hdf5",
                    instruction="pick up the bowl",
                    episode_lengths=[3, 4],
                ),
                "second": write_task_file(
                    path=root / "second_demo.hdf5",
                    instruction="place the bowl on the plate",
                    episode_lengths=[2, 3],
                    action_offset=1000.0,
                    state_offset=500.0,
                ),
            },
        )

    def test_shared_stats_count_each_training_frame_once(self):
        """Both tasks contribute their real actions and states, never padding rows."""
        indices = list(range(len(self.dataset)))
        normalizer = fit_normalizer(dataset=self.dataset, sample_indices=indices)

        # Ground-truth per-frame actions and states pooled across both tasks.
        actions = torch.stack([self.dataset.actions[idx] for idx in indices])
        robot_states = self.dataset.robot_states[indices]
        self.assertTrue(any(self.dataset.task[idx] == "second" for idx in indices))
        torch.testing.assert_close(normalizer.actions_mean, actions.mean(dim=0))
        torch.testing.assert_close(normalizer.actions_std, actions.std(dim=0))
        torch.testing.assert_close(normalizer.robot_states_mean, robot_states.mean(dim=0))
        torch.testing.assert_close(normalizer.robot_states_std, robot_states.std(dim=0))

        # Padding rows are all zero; the fitted mean must reflect the shifted second task.
        self.assertGreater(normalizer.actions_mean[0].item(), 0.0)

    def test_changing_held_out_frames_leaves_stats_unchanged(self):
        """Held-out frames and their padding rows never enter the statistics."""
        train_indices = [
            idx for idx in range(len(self.dataset))
            if self.dataset.episode_key[idx] == ("first", "demo_0")
        ]
        validation_indices = [
            idx for idx in range(len(self.dataset)) if idx not in set(train_indices)
        ]
        before = fit_normalizer(dataset=self.dataset, sample_indices=train_indices)

        for idx in validation_indices:
            action_idx = idx + int(self.dataset.actions_offset[idx])
            self.dataset.actions_padded[action_idx] += 1000.0
            self.dataset.robot_states[idx] += 1000.0
        after = fit_normalizer(dataset=self.dataset, sample_indices=train_indices)

        for key in ("actions_mean", "actions_std", "robot_states_mean", "robot_states_std"):
            torch.testing.assert_close(getattr(before, key), getattr(after, key), rtol=0, atol=0)

    def test_stats_are_pooled_not_per_task(self):
        """Two tasks share one normalizer whose mean sits between the task means."""
        task_means = {}
        for task in ("first", "second"):
            indices = [
                idx for idx in range(len(self.dataset))
                if self.dataset.task[idx] == task
            ]
            task_means[task] = fit_normalizer(
                dataset=self.dataset, sample_indices=indices
            ).actions_mean[0].item()
        combined = fit_normalizer(
            dataset=self.dataset, sample_indices=list(range(len(self.dataset)))
        ).actions_mean[0].item()
        low, high = sorted(task_means.values())
        self.assertLess(low, combined)
        self.assertLess(combined, high)


class TaskSamplingVerificationTests(unittest.TestCase):
    def test_frame_uniform_task_mix_matches_training_frames(self):
        """Batches sample tasks by training-frame share, not equally per task."""
        directory = self.enterContext(TemporaryDirectory())
        root = Path(directory)
        # Both tasks keep one training demo after a 50% split: 500 vs 1250 frames.
        write_task_file(
            path=root / "first_demo.hdf5",
            instruction="pick up the bowl",
            episode_lengths=[500, 500],
        )
        write_task_file(
            path=root / "second_demo.hdf5",
            instruction="place the bowl on the plate",
            episode_lengths=[1250, 1250],
            action_offset=1000.0,
            state_offset=500.0,
        )
        config = {
            "dataset": {"root": str(root), "tasks": ["first", "second"]},
            "model": {"action_chunk_size": 2},
            "batch_size": 2,
            "shuffle": True,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": False,
            "persistent_workers": False,
            "seed": 42,
            "validation": {"enabled": True, "fraction": 0.5},
        }
        train_loader, _, _ = build_data(config)
        dataset = train_loader.dataset.dataset
        train_indices = train_loader.dataset.indices
        expected = {
            task: sum(1 for idx in train_indices if dataset.task[idx] == task)
            for task in ("first", "second")
        }
        self.assertEqual(expected, {"first": 500, "second": 1250})

        # Sample 500 early batches so a task-grouped sampler cannot pass by epoch totals.
        observed = {"first": 0, "second": 0}
        for step, batch in enumerate(train_loader):
            for task in batch["task"]:
                observed[task] += 1
            if step == 499:
                break
        total = sum(observed.values())
        expected_total = sum(expected.values())
        first_share = observed["first"] / total
        expected_first_share = expected["first"] / expected_total
        self.assertAlmostEqual(first_share, expected_first_share, delta=0.03)
        # Frame-uniform leaves the bigger task dominant instead of a 50/50 mix.
        self.assertGreater(abs(first_share - 0.5), 0.15)


class LoaderGuardTests(unittest.TestCase):
    def test_drop_last_empty_loader_is_rejected(self):
        """A loader that can yield no batches must fail instead of spinning forever."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_task_file(
                path=root / "first_demo.hdf5",
                instruction="pick up the bowl",
                episode_lengths=[3],
            )
            config = {
                "dataset": {"root": str(root), "tasks": ["first"]},
                "model": {"action_chunk_size": 2},
                "batch_size": 4,
                "shuffle": False,
                "num_workers": 0,
                "pin_memory": False,
                "drop_last": True,
                "persistent_workers": False,
                "seed": 42,
                "validation": {"enabled": False, "fraction": 0.1},
            }
            with self.assertRaisesRegex(ValueError, "contains no batches"):
                build_data(config)


class SplitProvenanceTests(unittest.TestCase):
    def test_saved_split_and_fingerprint_track_each_task_and_data(self):
        """Checkpoint provenance keeps task-qualified episodes and reacts to data changes."""
        directory = self.enterContext(TemporaryDirectory())
        root = Path(directory)
        task_files = {
            "first": write_task_file(
                path=root / "first_demo.hdf5",
                instruction="pick up the bowl",
                episode_lengths=[3, 4],
            ),
            "second": write_task_file(
                path=root / "second_demo.hdf5",
                instruction="place the bowl on the plate",
                episode_lengths=[2, 3],
                action_offset=1000.0,
                state_offset=500.0,
            ),
        }
        dataset = LiberoSpatialDataset(H=2, task_files=task_files)
        config = {
            "dataset": {"root": str(root), "tasks": ["first", "second"]},
            "model": {"action_chunk_size": 2},
            "batch_size": 2,
            "shuffle": False,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": False,
            "persistent_workers": False,
            "seed": 7,
            "validation": {"enabled": True, "fraction": 0.5},
        }
        train_loader, val_loader, _ = build_data(config)
        split = episode_split(train_loader=train_loader, val_loader=val_loader)
        # Overlapping demo names stay paired with their own task in both subsets.
        self.assertEqual(len(split["validation"]), 2)
        self.assertEqual({task for task, _ in split["validation"]}, {"first", "second"})
        self.assertEqual({task for task, _ in split["train"]}, {"first", "second"})
        self.assertEqual(set(split["train"]) & set(split["validation"]), set())
        self.assertEqual(
            set(split["train"]) | set(split["validation"]),
            {("first", "demo_0"), ("first", "demo_1"), ("second", "demo_0"), ("second", "demo_1")},
        )
        self.assertEqual(len(split["fingerprint"]), 64)

        # Changing a loaded frame must change the data fingerprint.
        train_loader.dataset.dataset.robot_states[0] += 1
        changed = episode_split(train_loader=train_loader, val_loader=val_loader)
        self.assertNotEqual(split["fingerprint"], changed["fingerprint"])

    def test_no_validation_split_records_all_episodes_as_training(self):
        """Without validation, provenance keeps every task episode in train and none held out."""
        directory = self.enterContext(TemporaryDirectory())
        root = Path(directory)
        task_files = {
            "first": write_task_file(
                path=root / "first_demo.hdf5",
                instruction="pick up the bowl",
                episode_lengths=[3, 4],
            ),
            "second": write_task_file(
                path=root / "second_demo.hdf5",
                instruction="place the bowl on the plate",
                episode_lengths=[2, 3],
            ),
        }
        config = {
            "dataset": {"root": str(root), "tasks": ["first", "second"]},
            "model": {"action_chunk_size": 2},
            "batch_size": 2,
            "shuffle": False,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": False,
            "persistent_workers": False,
            "seed": 7,
            "validation": {"enabled": False, "fraction": 0.5, "every_n_steps": 1},
        }
        train_loader, val_loader, _ = build_data(config)
        self.assertIsNone(val_loader)
        split = episode_split(train_loader=train_loader, val_loader=val_loader)
        self.assertEqual(split["validation"], [])
        self.assertEqual(
            split["train"],
            [
                ("first", "demo_0"),
                ("first", "demo_1"),
                ("second", "demo_0"),
                ("second", "demo_1"),
            ],
        )
        self.assertEqual(len(split["fingerprint"]), 64)


if __name__ == "__main__":
    unittest.main()