import argparse
from pathlib import Path
import sys
import yaml
from torch.utils.data import DataLoader
import torch
import torch.nn as nn

# custom modules
from nano_pi0.data import LiberoSpatialDataset
from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.normalizer import Normalizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))



""" Train the Nano Pi 0 """

CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"


def load_config(path=CONFIG_PATH):
    with open(path) as file:
        return yaml.safe_load(file) or {}


def train(*, config_path=CONFIG_PATH):
    config = load_config(config_path)

    libero_dataset = LiberoSpatialDataset()

    libero_dataloader = DataLoader(
        dataset=libero_dataset,
        batch_size=config["batch_size"],
        shuffle=config["shuffle"],
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"], 
        drop_last=config["drop_last"],
        persistent_workers=config["persistent_workers"]
    )

    model  = NanoPi0()
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    device = torch.device("cuda")
    model.to(device)

    normalizer = Normalizer.fit(actions_padded=libero_dataset.actions_padded, robot_states=libero_dataset.robot_states, is_padded=libero_dataset.is_padded)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    for epoch in range(config["epochs"]):
        for batch in libero_dataloader:
            
            # batch.keys() => 
            # ['instructions', 'actions', 'robot_states', 
            # 'agentview_rgb', 'eye_in_hand_rgb', 'episode', 
            # 't', 'is_padded']

            instructions = batch["instructions"]
            robot_states = batch["robot_states"]
            cam_obs = (batch["agentview_rgb"], batch["eye_in_hand_rgb"])
            gt_actions = batch["actions"]
            is_padded = batch["is_padded"]

            # normalize inputs 
            norm_actions_padded, norm_robot_states = normalizer.normalize(robot_states=robot_states, actions_padded=gt_actions)
            
            # move to  device
            norm_actions_padded = norm_actions_padded.to(device)
            norm_robot_states = norm_robot_states.to(device)
            cam_obs = (cam_obs[0].to(device), cam_obs[1].to(device))
            is_padded = is_padded.to(device)

            # sample tau
            tau     = torch.rand(norm_actions_padded.shape[0], device=device) #(B,)
            noise   = torch.randn_like(norm_actions_padded, device=device) # (B, action_dim, action_chunk_size)
            

            # generate noisy actions
            tau_    = tau[:, None, None].expand(-1, norm_actions_padded.shape[1], norm_actions_padded.shape[2])
            
            # print(f"tau_.device => {tau_.device}")
            # print(f"noise.device => {noise.device}")
            # print(f"norm_actions_padded.device => {norm_actions_padded.device}")
            # print(f"--------------------------------\n")

            noisy_actions = (1 - tau_) * noise +  tau_ * norm_actions_padded
            
            # forward pass
            velocity = model(instructions=instructions, 
                        is_padded=is_padded,
                        robot_states=norm_robot_states, 
                        cam_obs=cam_obs, 
                        noisy_actions=noisy_actions, 
                        tau=tau)
            
            pad_mask = ~is_padded
            target = (norm_actions_padded[pad_mask] - noise[pad_mask])
            loss = loss_fn(velocity[pad_mask], target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args()
    train(config_path=args.config)