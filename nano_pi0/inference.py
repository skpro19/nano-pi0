""" inference script for the nano-pi0 """

import argparse

from nano_pi0.nano_pi0 import NanoPi0
from pathlib import Path
import torch
from typing import Any
from torch.utils.data import DataLoader

from nano_pi0.normalizer import Normalizer
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.config import dataset_paths
from nano_pi0.constants import ACTION_DIM, CAMERA_OBS_KEYS
from nano_pi0.dataset import LiberoSpatialDataset



def _validate_ckpt(*, ckpt: dict[str, Any], model: NanoPi0) -> None:
    """Reject checkpoints whose frozen VLM or expert layout differs."""
    identity = {
        "vlm_id": model.vlm.model_path,
        "vlm_revision": model.vlm.revision,
        "expert": type(model.action_expert).__name__,
        "heads": model.action_expert.nhead,
    }
    if ckpt.get("model_identity") != identity:
        raise ValueError("Incompatible checkpoint model_identity")


def load_policy(
    *,
    ckpt_path: Path,
    device: torch.device = torch.device("cuda"),
    vlm=None) -> dict[str, Any]:
    """Load the policy from the path, optionally reusing a loaded frozen VLM."""
    ckpt = read_checkpoint(ckpt_path)

    # Reject mismatched frozen VLM identity before constructing the action expert.
    if vlm is not None:
        identity = ckpt.get("model_identity", {})
        if identity.get("vlm_id") != vlm.model_path or identity.get("vlm_revision") != vlm.revision:
            raise ValueError("Incompatible checkpoint model_identity for reused VLM")

    # Restore the trained architecture independently of the current training YAML.
    model = NanoPi0(
        vlm_revision=ckpt["model_identity"]["vlm_revision"],
        vlm=vlm,
        **ckpt["config"]["model"],
    )
    _validate_ckpt(ckpt=ckpt, model=model)
    model.action_expert.load_state_dict(ckpt["action_expert"], strict=True, assign=False)
    model.to(device)
    model.eval()

    # load normalizer and move to device
    normalizer = Normalizer.from_state_dict(ckpt["normalizer"]).to(device)
    
    return {
        "model": model,
        "config": ckpt["config"],
        "task_files": dataset_paths(ckpt["config"]["dataset"]),
        "normalizer": normalizer,
        "device": device
    }

def predict_action_chunk(
    *,
    policy: dict[str, Any],
    instructions: list[str],
    robot_states: torch.Tensor,
    cam_obs: tuple[torch.Tensor, ...],
    num_action_steps: int,
    initial_noise: torch.Tensor | None = None):
    """Predict denormalized actions, optionally starting from caller-sampled noise."""
    
    if type(num_action_steps) is not int or num_action_steps < 1:
        raise ValueError("num_action_steps must be a positive integer")

    # unpack policy
    model = policy["model"]
    normalizer = policy["normalizer"]
    device = policy["device"]



    # move tensors to device
    robot_states = robot_states.to(device)
    cam_obs = tuple(obs.to(device) for obs in cam_obs)

    B = robot_states.shape[0]

    # normalize inputs
    norm_robot_states = normalizer.normalize_robot_states(robot_states=robot_states).to(device)    
    
    # Keep the usual single RNG draw unless the caller supplies per-example noise.
    shape = (B, model.action_chunk_size, ACTION_DIM)
    if initial_noise is None:
        noisy_actions = torch.randn(*shape, device=device)
    elif initial_noise.shape != shape:
        raise ValueError(f"initial_noise must have shape {shape}")
    else:
        noisy_actions = initial_noise.to(device)
    
    # generate False padded mask
    is_padded = torch.zeros(B, model.action_chunk_size, dtype=torch.bool, device=device)

    
    with torch.inference_mode():
        # vlm encodings
        vlm_tokens, vlm_key_padding_mask = model.encode_observations(instructions=instructions, 
                                                                cam_obs=cam_obs)
        for i in range(num_action_steps):
            tau_i = i / num_action_steps
            step = 1.0 / num_action_steps
            
            tau = torch.full((B,), tau_i, dtype=torch.float32, device=device)
            
            # forward pass
            # pred_velocity = model(instructions=instructions,
            #                     is_padded=is_padded,
            #                     robot_states=norm_robot_states,
            #                     cam_obs=cam_obs,
            #                     noisy_actions=noisy_actions,
            #                     tau=tau)

            # action expert forward pass
            pred_velocity = model.action_expert(is_padded=is_padded,
                                                vlm_tokens=vlm_tokens,
                                                vlm_key_padding_mask=vlm_key_padding_mask,
                                                robot_states=norm_robot_states,
                                                noisy_actions=noisy_actions,
                                                tau=tau)
            
            noisy_actions = noisy_actions + step * pred_velocity

        # denormalize actions
        denormalized_actions = normalizer.denormalize_actions(actions=noisy_actions)

    return denormalized_actions


def parse_args(*, argv=None):
    """Select a checkpoint for the inference smoke test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    policy = load_policy(ckpt_path=parse_args().checkpoint, device=torch.device("cuda"))

    # # unpack policy
    # device = policy["device"]
    # model = policy["model"]
    # normalizer = policy["normalizer"]

    dataset = LiberoSpatialDataset(
        H=policy["model"].action_chunk_size,
        task_files=policy["task_files"],
    )
    dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

    batch_0 = next(iter(dataloader))

    instructions = batch_0["instructions"]
    robot_states = batch_0["robot_states"]
    cam_obs  = tuple(batch_0["cameras"][obs_key] for obs_key in CAMERA_OBS_KEYS)
    num_action_steps = policy["config"]["rollout"]["num_action_steps"]

    predictions = predict_action_chunk(policy=policy,
                                      instructions=instructions,
                                      robot_states=robot_states,
                                      cam_obs=cam_obs,
                                      num_action_steps=num_action_steps)
    