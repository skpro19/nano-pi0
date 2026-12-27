""" End to end model for the Nano Pi 0 """

import torch
import torch.nn as nn

from nano_pi0.vlm import SmolVLM2Wrapper
from nano_pi0.action_expert import ActionExpert


class NanoPi0(nn.Module):

    def __init__(
        self,
        *,
        action_chunk_size: int,
        action_expert: dict[str, int],
        vlm_revision: str | None = None):
        """Build the configured action expert against the selected frozen VLM snapshot."""
        super().__init__()

        self.action_chunk_size = action_chunk_size
        self.vlm = SmolVLM2Wrapper(revision=vlm_revision)
        self.action_expert = ActionExpert(d_vlm=self.vlm.d_vlm, **action_expert)

    def encode_observations(self, *, instructions, cam_obs):
        """Prepare frozen visual context and its padding mask for the action expert."""
        tokens, attention_mask = self.vlm(instructions=instructions, images=cam_obs)
        tokens = tokens.to(dtype=self.action_expert.vlm_projection.weight.dtype)
        return tokens, ~attention_mask.bool()

    def forward(
        self,
        *,
        instructions: list[str],
        is_padded: torch.Tensor,
        robot_states: torch.Tensor,
        cam_obs: tuple[torch.Tensor, ...],
        noisy_actions: torch.Tensor,
        tau: torch.Tensor):
        """Predict action velocities from the current observations and noisy actions."""
        vlm_tokens, vlm_key_padding_mask = self.encode_observations(
            instructions=instructions, cam_obs=cam_obs
        )

        return self.action_expert(
            is_padded=is_padded,
            vlm_tokens=vlm_tokens,
            vlm_key_padding_mask=vlm_key_padding_mask,
            robot_states=robot_states,
            noisy_actions=noisy_actions,
            tau=tau,
        )
