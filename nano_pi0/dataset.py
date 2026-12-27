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

DEFAULT_HDF5 = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "libero_spatial"
    / "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)

class LiberoSpatialDataset(Dataset):

    def __init__(self, *, H: int, hdf5_file=DEFAULT_HDF5):
        """Load episodes with H-step action chunks padded at episode boundaries."""
        with h5py.File(hdf5_file, mode="r") as file:
            data = file["data"]

            # recover dimensions from demo_0
            action_dim          = data["demo_0/actions"].shape[1] # (98, 7)
            robot_states_dim    = data[f"demo_0/{ROBOT_STATE_OBS_KEY}"].shape[1] # (98, 9)
            if action_dim != ACTION_DIM:
                raise ValueError(
                    f"Expected {ACTION_DIM}-dim actions, got {action_dim}"
                )
            if robot_states_dim != ROBOT_STATE_DIM:
                raise ValueError(
                    f"Expected {ROBOT_STATE_DIM}-dim robot_states, got {robot_states_dim}"
                )
            camera_res = {
                obs_key: data[f"demo_0/obs/{obs_key}"].shape[1]
                for obs_key in CAMERA_OBS_KEYS
            }

            # define accumalators
            self.actions_padded     = torch.zeros(0, action_dim, dtype=torch.float32)
            self.robot_states       = torch.zeros(0, robot_states_dim, dtype=torch.float32)
            self.cameras = {
                obs_key: torch.zeros(
                    0, camera_res[obs_key], camera_res[obs_key], 3, dtype=torch.uint8
                )
                for obs_key in CAMERA_OBS_KEYS
            }
            self.is_padded          = torch.zeros(0, dtype=torch.bool)

            actions = torch.zeros(0, action_dim, dtype=torch.float32)

            # idx offset to get corresponding position in self.actions_padded
            self.actions_offset = torch.zeros(0, dtype=torch.int64)
            # [start_idx, end_idx] of each demo
            self.cum_size  = []
            
            # per-sample provenance
            self.episode    = []
            self.t          = torch.zeros(0, dtype=torch.int64)
            self.instructions = json.loads(data.attrs["problem_info"])["language_instruction"]
            self.H = H

            for idx, key in enumerate(data.keys()):
                
                # drop the first action
                demo_action          =  torch.from_numpy(data[f"{key}/actions"][1:]).to(torch.float32)
                
                # drop the last robot state
                robot_states         =  torch.from_numpy(data[f"{key}/{ROBOT_STATE_OBS_KEY}"][:-1]).to(torch.float32)

                # drop the last camera frame
                camera_frames = {
                    obs_key: torch.from_numpy(
                        data[f"{key}/obs/{obs_key}"][:-1]
                    ).to(torch.uint8)
                    for obs_key in CAMERA_OBS_KEYS
                }

                prev_sz_actions     = actions.shape[0]
                actions             = torch.concat([actions, demo_action], dim=0)
                new_sz_actions      = actions.shape[0]

                demo_action_padded  = torch.concat([demo_action, torch.zeros(H - 1, action_dim)], dim=0)
                self.actions_padded = torch.concat([self.actions_padded, demo_action_padded], dim=0)

                # update padding
                padding =  torch.full((demo_action_padded.shape[0],), False, dtype=torch.bool)
                # Start after the last real action, including when H=1 adds no padding.
                padding[demo_action.shape[0]:] = True
                self.is_padded = torch.concat([self.is_padded, padding], dim=0)

                self.cum_size.append((prev_sz_actions, new_sz_actions))

                # provenance for every frame in this episode
                self.episode.extend([key] * demo_action.shape[0])
                self.t = torch.concat([self.t, torch.arange(demo_action.shape[0], dtype=torch.int64)], dim=0)

                # calculating offset
                offset = idx * (self.H - 1)

                # update self.actions_offset
                self.actions_offset = torch.concat([self.actions_offset, torch.zeros(demo_action.shape[0], dtype=torch.int64)])
                self.actions_offset[self.cum_size[idx][0]:self.cum_size[idx][1]] = offset

                # update robot_state
                self.robot_states    = torch.concat([self.robot_states, robot_states], dim=0)

                # update camera frames
                for obs_key, frames in camera_frames.items():
                    self.cameras[obs_key] = torch.concat(
                        [self.cameras[obs_key], frames], dim=0
                    )

    def __getitem__(self, idx):
        """Pair current camera views and robot state with the upcoming action chunk."""

        offset = self.actions_offset[idx]

        return {
            "instructions": self.instructions,
            "actions": self.actions_padded[idx + offset: idx + offset + self.H],
            "robot_states": self.robot_states[idx],
            "cameras": {obs_key: frames[idx] for obs_key, frames in self.cameras.items()},
            "episode": self.episode[idx],
            "t": int(self.t[idx]),
            "is_padded": self.is_padded[idx + offset: idx + offset + self.H],
            }

    def __len__(self):
        return self.cum_size[-1][1]
