"""Train Nano Pi 0 on LIBERO action chunks."""

import argparse
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.dataset import LiberoSpatialDataset
from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.normalizer import Normalizer

CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"


def load_config(path=CONFIG_PATH):
    with open(path) as file:
        return yaml.safe_load(file) or {}


def tensorboard_writer(settings):
    if not settings.get("enabled", False):
        return nullcontext()

    log_dir = PROJECT_ROOT / settings.get("log_dir", "outputs/tensorboard")
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    return SummaryWriter(log_dir=str(log_dir / run_name))


def train(*, config_path=CONFIG_PATH):
    config = load_config(config_path)
    settings = config.get("tensorboard", {})
    log_interval = settings.get("log_every_n_steps", 1)
    if settings.get("enabled", False) and (type(log_interval) is not int or log_interval < 1):
        raise ValueError("tensorboard.log_every_n_steps must be a positive integer")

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

    model = NanoPi0()
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    device = torch.device("cuda")
    model.to(device)

    normalizer = Normalizer.fit(
        actions_padded=libero_dataset.actions_padded,
        robot_states=libero_dataset.robot_states,
        is_padded=libero_dataset.is_padded,
    )
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    global_step = 0
    with tensorboard_writer(settings) as writer:
        for epoch in range(config["epochs"]):
            if writer is not None:
                epoch_squared_error = torch.zeros((), device=device, dtype=torch.float64)
                epoch_elements = 0

            for batch in libero_dataloader:
                norm_actions_padded, norm_robot_states = normalizer.normalize(
                    robot_states=batch["robot_states"],
                    actions_padded=batch["actions"],
                )
                norm_actions_padded = norm_actions_padded.to(device)
                norm_robot_states = norm_robot_states.to(device)
                cam_obs = (batch["agentview_rgb"].to(device), batch["eye_in_hand_rgb"].to(device))
                is_padded = batch["is_padded"].to(device)

                # Interpolate from noise to actions at one flow time per sample.
                tau = torch.rand(norm_actions_padded.shape[0], device=device)
                noise = torch.randn_like(norm_actions_padded)
                tau_ = tau[:, None, None]
                noisy_actions = (1 - tau_) * noise + tau_ * norm_actions_padded

                velocity = model(
                    instructions=batch["instructions"],
                    is_padded=is_padded,
                    robot_states=norm_robot_states,
                    cam_obs=cam_obs,
                    noisy_actions=noisy_actions,
                    tau=tau,
                )
                valid_mask = ~is_padded
                target = norm_actions_padded[valid_mask] - noise[valid_mask]
                loss = loss_fn(velocity[valid_mask], target)

                optimizer.zero_grad()
                loss.backward()
                should_log = writer is not None and (global_step + 1) % log_interval == 0
                if should_log:
                    gradients = [
                        param.grad for param in model.action_expert.parameters()
                        if param.grad is not None
                    ]
                    grad_norm = nn.utils.get_total_norm(gradients)

                optimizer.step()
                global_step += 1
                if writer is not None:
                    # Weight each batch mean by its number of non-padded action elements.
                    epoch_squared_error.add_(loss.detach(), alpha=target.numel())
                    epoch_elements += target.numel()

                if should_log:
                    writer.add_scalar("train/loss", loss.item(), global_step)
                    writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], global_step)
                    writer.add_scalar("train/grad_norm", grad_norm.item(), global_step)

            if writer is not None and epoch_elements:
                epoch_loss = epoch_squared_error.item() / epoch_elements
                writer.add_scalar("epoch/loss", epoch_loss, epoch + 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args()
    train(config_path=args.config)
