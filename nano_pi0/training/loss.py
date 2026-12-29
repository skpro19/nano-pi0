"""Shared flow-matching loss for training and validation."""

import torch
import torch.nn as nn

from nano_pi0.constants import CAMERA_OBS_KEYS
from nano_pi0.training.features import batch_sample_keys


def flow_matching_loss(
    *,
    model,
    normalizer,
    batch,
    device,
    noise_generator=None,
    feature_cache=None,
    pre_normalized=False):
    """Compute masked flow-matching velocity loss for one online, cached or resident batch."""
    if pre_normalized:
        norm_actions_padded = batch["actions"].to(device)
        norm_robot_states = batch["robot_states"].to(device)
    else:
        if normalizer is None:
            raise ValueError("normalizer is required unless pre_normalized is true")
        norm_actions_padded, norm_robot_states = normalizer.normalize(
            robot_states=batch["robot_states"],
            actions_padded=batch["actions"],
        )
        norm_actions_padded = norm_actions_padded.to(device)
        norm_robot_states = norm_robot_states.to(device)
    is_padded = batch["is_padded"].to(device)

    # Interpolate from noise to actions at one flow time per sample.
    tau = torch.rand(
        (norm_actions_padded.shape[0],),
        device=device,
        dtype=norm_actions_padded.dtype,
        generator=noise_generator,
    )
    noise = torch.randn(
        norm_actions_padded.shape,
        device=device,
        dtype=norm_actions_padded.dtype,
        generator=noise_generator,
    )
    tau_ = tau[:, None, None]
    noisy_actions = (1 - tau_) * noise + tau_ * norm_actions_padded

    if "vlm_tokens" in batch:
        vlm_tokens = batch["vlm_tokens"].to(
            device=device,
            dtype=model.action_expert.vlm_projection.weight.dtype,
        )
        vlm_key_padding_mask = batch["vlm_key_padding_mask"].to(device)
        velocity = model.action_expert(
            is_padded=is_padded,
            vlm_tokens=vlm_tokens,
            vlm_key_padding_mask=vlm_key_padding_mask,
            robot_states=norm_robot_states,
            noisy_actions=noisy_actions,
            tau=tau,
        )
    elif feature_cache is None:
        cam_obs = tuple(batch["cameras"][key].to(device) for key in CAMERA_OBS_KEYS)
        velocity = model(
            instructions=batch["instructions"],
            is_padded=is_padded,
            robot_states=norm_robot_states,
            cam_obs=cam_obs,
            noisy_actions=noisy_actions,
            tau=tau,
        )
    else:
        vlm_tokens, vlm_key_padding_mask = feature_cache.gather(
            keys=batch_sample_keys(batch=batch),
            device=device,
            dtype=model.action_expert.vlm_projection.weight.dtype,
        )
        velocity = model.action_expert(
            is_padded=is_padded,
            vlm_tokens=vlm_tokens,
            vlm_key_padding_mask=vlm_key_padding_mask,
            robot_states=norm_robot_states,
            noisy_actions=noisy_actions,
            tau=tau,
        )
    # True means padding for attention; invert it to select real targets.
    valid_mask = ~is_padded
    prediction = velocity[valid_mask]
    target = norm_actions_padded[valid_mask] - noise[valid_mask]
    if target.numel() == 0:
        raise ValueError("Batch contains no valid action targets")
    loss = nn.functional.mse_loss(prediction, target)
    return loss, target.numel()
