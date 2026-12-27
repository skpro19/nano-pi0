"""LIBERO Spatial demonstrations loaded from one or more task files."""

import json
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset

from nano_pi0.constants import (
    ACTION_DIM,
    CAMERA_OBS_KEYS,
    ROBOT_STATE_DIM,
    ROBOT_STATE_OBS_KEY,
)


class LiberoSpatialDataset(Dataset):
    """Multi-task dataset whose action chunks stop at episode and file boundaries."""

    def __init__(self, *, H: int, task_files: dict[str, Path]):
        """Load every demo of every task file, keeping task and episode provenance."""
        if not task_files:
            raise ValueError("task_files must map at least one task name to an HDF5 file")
        if type(H) is not int or H < 1:
            raise ValueError("H must be a positive integer")
        for task in task_files:
            if not isinstance(task, str) or not task.strip():
                raise ValueError("task_files keys must be non-empty task names")

        self.task_files = {task: Path(path) for task, path in task_files.items()}
        self.H = H

        # Accumulate per-episode tensors once, then concatenate to avoid O(n^2) copies.
        actions_blocks = []
        padded_action_blocks = []
        padding_blocks = []
        offset_blocks = []
        robot_state_blocks = []
        camera_blocks = {obs_key: [] for obs_key in CAMERA_OBS_KEYS}
        t_blocks = []

        # Per-sample provenance: task name, demo key and the file's instruction.
        # episode_key pairs task and demo name because demo_0 repeats across files.
        self.cum_size = []
        self.task = []
        self.episode = []
        self.episode_key = []
        self.instructions = []

        # Running sample and padded-row counts across files and episodes.
        sample_total = 0
        padded_total = 0
        expected_layout = None
        for task, hdf5_file in self.task_files.items():
            task_start_samples = sample_total
            with h5py.File(hdf5_file, mode="r") as file:
                data = file["data"]
                instruction = json.loads(data.attrs["problem_info"])["language_instruction"]
                for key in sorted(data.keys()):
                    # Actions lag the observations by one step: drop the first
                    # action and the last observation of every demo.
                    demo_action = torch.from_numpy(data[f"{key}/actions"][1:]).to(torch.float32)
                    robot_states = torch.from_numpy(
                        data[f"{key}/{ROBOT_STATE_OBS_KEY}"][:-1]
                    ).to(torch.float32)
                    camera_frames = {
                        obs_key: torch.from_numpy(
                            data[f"{key}/obs/{obs_key}"][:-1]
                        ).to(torch.uint8)
                        for obs_key in CAMERA_OBS_KEYS
                    }
                    _check_shapes(
                        action_shape=tuple(demo_action.shape),
                        robot_state_shape=tuple(robot_states.shape),
                        camera_shapes={
                            obs_key: tuple(frames.shape)
                            for obs_key, frames in camera_frames.items()
                        },
                        source=f"{task}/{key}",
                    )

                    length = demo_action.shape[0]
                    if length == 0:
                        continue

                    # Camera resolution must match across tasks so batches collate.
                    layout = (
                        tuple(robot_states.shape[1:]),
                        tuple(
                            (obs_key, tuple(frames.shape[1:]))
                            for obs_key, frames in camera_frames.items()
                        ),
                    )
                    if expected_layout is None:
                        expected_layout = layout
                    elif layout != expected_layout:
                        raise ValueError(
                            f"Inconsistent demo layout in {task}/{key}: {layout} != {expected_layout}"
                        )

                    self.cum_size.append((sample_total, sample_total + length))

                    # Padded block layout: the episode's actions followed by H-1 zero
                    # rows, so a chunk starting at its last frame never crosses into
                    # the next episode or the next task file.
                    actions_blocks.append(demo_action)
                    padded_action_blocks.append(
                        torch.cat([demo_action, torch.zeros(H - 1, ACTION_DIM)], dim=0)
                    )

                    # Flag the padding rows appended after the last real action.
                    padding = torch.zeros(length + H - 1, dtype=torch.bool)
                    padding[length:] = True
                    padding_blocks.append(padding)

                    # Offset moves a sample index into its episode's padded block.
                    offset_blocks.append(
                        torch.full((length,), padded_total - sample_total, dtype=torch.int64)
                    )

                    robot_state_blocks.append(robot_states)
                    for obs_key, frames in camera_frames.items():
                        camera_blocks[obs_key].append(frames)
                    t_blocks.append(torch.arange(length, dtype=torch.int64))

                    self.task.extend([task] * length)
                    self.episode.extend([key] * length)
                    self.episode_key.extend([(task, key)] * length)
                    self.instructions.extend([instruction] * length)

                    sample_total += length
                    padded_total += length + H - 1

            # Every configured task must contribute usable demonstrations to training.
            if sample_total == task_start_samples:
                raise ValueError(f"Task {task!r} contains no demonstrations")

        if not self.cum_size:
            raise ValueError("task_files contain no demonstrations")

        self.actions_padded = torch.cat(padded_action_blocks, dim=0)
        self.robot_states = torch.cat(robot_state_blocks, dim=0)
        self.cameras = {
            obs_key: torch.cat(blocks, dim=0) for obs_key, blocks in camera_blocks.items()
        }
        self.is_padded = torch.cat(padding_blocks, dim=0)
        self.actions_offset = torch.cat(offset_blocks, dim=0)
        self.t = torch.cat(t_blocks, dim=0)
        # Keep raw actions for provenance lookups; not exposed in samples.
        self.actions = torch.cat(actions_blocks, dim=0)

    def __getitem__(self, idx):
        """Pair current camera views and robot state with the upcoming action chunk."""
        # Sample index shifted into the episode's padded action block.
        start = idx + int(self.actions_offset[idx])
        chunk = self.actions_padded[start: start + self.H]
        if chunk.shape[0] != self.H:
            raise IndexError(f"Action chunk at sample {idx} crosses a padded block boundary")

        return {
            "instructions": self.instructions[idx],
            "actions": chunk,
            "robot_states": self.robot_states[idx],
            "cameras": {obs_key: frames[idx] for obs_key, frames in self.cameras.items()},
            "task": self.task[idx],
            "episode": self.episode[idx],
            "t": int(self.t[idx]),
            "is_padded": self.is_padded[start: start + self.H],
        }

    def __len__(self):
        return self.cum_size[-1][1]


def _check_shapes(*, action_shape, robot_state_shape, camera_shapes, source):
    """Validate one demo's action, robot-state and camera dimensions."""
    if len(action_shape) != 2 or action_shape[1] != ACTION_DIM:
        raise ValueError(f"{source}: expected {ACTION_DIM}-dim actions, got shape {action_shape}")
    if len(robot_state_shape) != 2 or robot_state_shape[1] != ROBOT_STATE_DIM:
        raise ValueError(
            f"{source}: expected {ROBOT_STATE_DIM}-dim robot_states, got shape {robot_state_shape}"
        )
    if action_shape[0] != robot_state_shape[0]:
        raise ValueError(
            f"{source}: action and robot-state lengths differ: "
            f"{action_shape[0]} != {robot_state_shape[0]}"
        )
    for obs_key, shape in camera_shapes.items():
        if len(shape) != 4 or shape[0] != action_shape[0] or shape[3] != 3:
            raise ValueError(f"{source}: unexpected {obs_key} camera shape {shape}")
