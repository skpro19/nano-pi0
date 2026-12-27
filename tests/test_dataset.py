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


def write_task_file(*, path: Path, instruction: str, episode_lengths: list[int]):
    """Create a small LIBERO-shaped HDF5 file with one instruction for the whole task."""
    with h5py.File(path, "w") as file:
        data = file.create_group("data")
        data.attrs["problem_info"] = json.dumps({"language_instruction": instruction})
        for index, length in enumerate(episode_lengths):
            demo = data.create_group(f"demo_{index}")
            # One extra record: actions drop the first step and observations drop the last.
            demo["actions"] = np.arange((length + 1) * 7, dtype=np.float32).reshape(length + 1, 7)
            demo[ROBOT_STATE_OBS_KEY] = np.zeros((length + 1, 9), dtype=np.float32)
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


if __name__ == "__main__":
    unittest.main()
