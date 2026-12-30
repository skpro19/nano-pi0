"""Batched inference with independent rollout noise streams."""

from collections.abc import Sequence
from typing import Any

import torch

from nano_pi0.constants import ACTION_DIM
from nano_pi0.inference import predict_action_chunk


def predict_batch(
    *,
    policy: dict[str, Any],
    instructions: list[str],
    robot_states: torch.Tensor,
    cam_obs: tuple[torch.Tensor, ...],
    generators: Sequence[torch.Generator],
    num_action_steps: int) -> torch.Tensor:
    """Predict one chunk per row using its persistent generator on the policy device."""
    batch_size = robot_states.shape[0]
    if not batch_size or len(generators) != batch_size:
        raise ValueError("Expected one generator per row of a nonempty batch")
    if len(instructions) != batch_size or any(cam.shape[0] != batch_size for cam in cam_obs):
        raise ValueError("Instructions, cameras and robot states must have the same batch size")

    # Match single-rollout draws even when the active batch changes size or order.
    shape = (1, policy["model"].action_chunk_size, ACTION_DIM)
    noise = torch.cat([
        torch.randn(*shape, device=policy["device"], generator=generator)
        for generator in generators
    ])
    return predict_action_chunk(
        policy=policy,
        instructions=instructions,
        robot_states=robot_states,
        cam_obs=cam_obs,
        num_action_steps=num_action_steps,
        initial_noise=noise,
    )
