""" End to end model for the Nano Pi 0 """

import torch
import torch.nn as nn

from nano_pi0.vlm import SmolVLM2Wrapper
from nano_pi0.action_expert import ActionExpert


class NanoPi0(nn.Module):

    def __init__(self):
        super().__init__()

        self.vlm = SmolVLM2Wrapper()
        self.action_expert = ActionExpert()

    def forward(
        self,
        *,
        instructions: list[str],
        is_padded: torch.Tensor,
        robot_states: torch.Tensor,
        cam_obs: tuple[torch.Tensor, ...],
        noisy_actions: torch.Tensor,
        tau: torch.Tensor):
        vlm_tokens, vlm_key_padding_mask = self.vlm(instructions=instructions, images=cam_obs)

        vlm_tokens = vlm_tokens.to(dtype=self.action_expert.vlm_projection.weight.dtype)
        vlm_key_padding_mask = ~vlm_key_padding_mask.bool()

        return self.action_expert(
            is_padded=is_padded,
            vlm_tokens=vlm_tokens,
            vlm_key_padding_mask=vlm_key_padding_mask,
            robot_states=robot_states,
            noisy_actions=noisy_actions,
            tau=tau,
        )
