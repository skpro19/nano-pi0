""" End to end model for the Nano Pi 0 """

import torch
import torch.nn as nn

from nano_pi0.vlm import SmolVLM2Wrapper
from nano_pi0.action_expert import ActionExpert


class VlmMetadata(nn.Module):
    """Keep frozen-VLM identity available without loading its weights."""

    def __init__(
        self,
        *,
        model_path: str,
        revision: str,
        d_vlm: int):
        super().__init__()
        if not isinstance(model_path, str) or not model_path:
            raise ValueError("VlmMetadata model_path must be a non-empty string")
        if not isinstance(revision, str) or not revision:
            raise ValueError("VlmMetadata revision must be a non-empty string")
        if type(d_vlm) is not int or d_vlm < 1:
            raise ValueError("VlmMetadata d_vlm must be a positive integer")
        self.model_path = model_path
        self.revision = revision
        self.d_vlm = d_vlm

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def forward(self, *, instructions, images):
        raise RuntimeError("VLM weights are not loaded; call model.load_vlm()")


class NanoPi0(nn.Module):

    def __init__(
        self,
        *,
        action_chunk_size: int,
        action_expert: dict[str, int],
        vlm_revision: str | None = None,
        vlm: nn.Module | None = None):
        """Build the configured action expert against the selected frozen VLM snapshot."""
        super().__init__()

        self.action_chunk_size = action_chunk_size
        self.vlm = vlm if vlm is not None else SmolVLM2Wrapper(revision=vlm_revision)
        if not isinstance(getattr(self.vlm, "d_vlm", None), int) or self.vlm.d_vlm < 1:
            raise ValueError("vlm must expose a positive integer d_vlm")
        self.action_expert = ActionExpert(d_vlm=self.vlm.d_vlm, **action_expert)

    def load_vlm(self):
        """Load the real frozen VLM lazily for online inference or rollouts."""
        if not isinstance(self.vlm, VlmMetadata):
            return self
        identity = self.vlm
        wrapper = SmolVLM2Wrapper(revision=identity.revision)
        if wrapper.model_path != identity.model_path or wrapper.d_vlm != identity.d_vlm:
            raise ValueError(
                f"Loaded VLM identity does not match cached features: "
                f"{wrapper.model_path}/{wrapper.d_vlm} != {identity.model_path}/{identity.d_vlm}"
            )
        device = next(self.action_expert.parameters()).device
        self.vlm = wrapper.to(device)
        return self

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
