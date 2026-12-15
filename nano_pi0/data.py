import json
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset

from nano_pi0.config import ACTION_CHUNK_SIZE

DEFAULT_HDF5 = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "libero_spatial"
    / "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)


class LiberoSpatialDataset(Dataset):

    def __init__(self,
                hdf5_file=DEFAULT_HDF5,
                H=ACTION_CHUNK_SIZE):

        with h5py.File(hdf5_file, mode="r") as file:
            data = file["data"]

            # recover dimensions from demo_0
            action_dim      = data["demo_0/actions"].shape[1] # (98, 7)
            robot_states_dim = data["demo_0/robot_states"].shape[1] # (98, 10)
            top_cam_res     = data["demo_0/obs/agentview_rgb"].shape[1] # (98, 128, 128, 3)
            wrist_cam_res   = data["demo_0/obs/eye_in_hand_rgb"].shape[1] # (98, 128, 128, 3)

            # accumalators
            self.actions_padded     = torch.zeros(0, action_dim, dtype=torch.float32)
            self.robot_states       = torch.zeros(0, robot_states_dim, dtype=torch.float32)
            self.top_cam            = torch.zeros(0, top_cam_res, top_cam_res, 3, dtype=torch.uint8)
            self.wrist_cam          = torch.zeros(0, wrist_cam_res, wrist_cam_res, 3, dtype=torch.uint8)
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

                demo_action          =  torch.from_numpy(data[f"{key}/actions"][:]).to(torch.float32)
                robot_states         =  torch.from_numpy(data[f"{key}/robot_states"][:]).to(torch.float32)
                top_cam              =  torch.from_numpy(data[f"{key}/obs/agentview_rgb"][:]).to(torch.uint8)
                wrist_cam            =  torch.from_numpy(data[f"{key}/obs/eye_in_hand_rgb"][:]).to(torch.uint8)

                prev_sz_actions     = actions.shape[0]
                actions             = torch.concat([actions, demo_action], dim=0)
                new_sz_actions      = actions.shape[0]

                demo_action_padded  = torch.concat([demo_action, torch.zeros(H - 1, action_dim)], dim=0)
                self.actions_padded = torch.concat([self.actions_padded, demo_action_padded], dim=0)

                # update padding

                padding =  torch.full((demo_action_padded.shape[0],), False, dtype=torch.bool)
                padding[1-H:] = True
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

                # update top_cam
                self.top_cam    = torch.concat([self.top_cam, top_cam], dim=0)

                # update wrist_cam
                self.wrist_cam  = torch.concat([self.wrist_cam, wrist_cam], dim=0)

    def __getitem__(self, idx):

        offset = self.actions_offset[idx]

        return {
            "instructions": self.instructions,
            "actions": self.actions_padded[idx + offset: idx + offset + self.H],
            "robot_states": self.robot_states[idx],
            "top_cam": self.top_cam[idx],
            "wrist_cam": self.wrist_cam[idx],
            "episode": self.episode[idx],
            "t": int(self.t[idx]),
            "is_padded": self.is_padded[idx + offset: idx + offset + self.H],
            }

    def __len__(self):
        return self.cum_size[-1][1]
