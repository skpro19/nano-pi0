"""Shared flow-matching loss for training and validation."""

import torch
import torch.nn as nn

from nano_pi0.constants import CAMERA_OBS_KEYS


def flow_matching_loss(
    *,
    model,
    normalizer,
    batch,
    device,
    noise_generator=None,
    diagnostics=None,
    conditioning=None):
    """Compute masked flow-matching velocity loss for one batch."""
    norm_actions_padded, norm_robot_states = normalizer.normalize(
        robot_states=batch["robot_states"],
        actions_padded=batch["actions"],
    )
    norm_actions_padded = norm_actions_padded.to(device)
    norm_robot_states = norm_robot_states.to(device)
    cam_obs = tuple(batch["cameras"][key].to(device) for key in CAMERA_OBS_KEYS)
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

    inputs = {
        "is_padded": is_padded,
        "robot_states": norm_robot_states,
        "cam_obs": cam_obs,
        "noisy_actions": noisy_actions,
        "tau": tau,
    }
    # The probe reuses this batch's noise and returns the unmodified baseline.
    if conditioning is not None and conditioning.donors:
        velocity = conditioning.predict(
            model=model,
            normalizer=normalizer,
            batch=batch,
            target=norm_actions_padded - noise,
            **inputs,
        )
    else:
        velocity = model(instructions=batch["instructions"], **inputs)
    # True means padding for attention; invert it to select real targets.
    valid_mask = ~is_padded
    prediction = velocity[valid_mask]
    target = norm_actions_padded[valid_mask] - noise[valid_mask]
    if target.numel() == 0:
        raise ValueError("Batch contains no valid action targets")
    loss = nn.functional.mse_loss(prediction, target)
    if diagnostics is not None:
        # Preserve the batch and horizon axes without changing the backward pass.
        with torch.no_grad():
            squared_errors = (velocity - (norm_actions_padded - noise)).square()
            diagnostics.update(squared_errors=squared_errors, tau=tau, is_padded=is_padded)
    return loss, target.numel()
