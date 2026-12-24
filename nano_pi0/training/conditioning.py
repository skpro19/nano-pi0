"""Paired validation probes for camera and robot-state conditioning."""

import random

import torch
from torch.utils.data import default_collate

from nano_pi0.constants import CAMERA_OBS_KEYS
from nano_pi0.training.diagnostics import EpochDiagnostics, diagnostic_groups
from nano_pi0.training.metrics import EpochMSE


TAU_GROUPS = diagnostic_groups({"loss_by_tau": True})
MODALITIES = ("camera", "state")


def donor_indices(*, episodes, seed):
    """Pair validation frames without replacement, minimizing same-episode swaps."""
    if len(episodes) < 2:
        return []
    groups = {}
    for index, episode in enumerate(episodes):
        groups.setdefault(episode, []).append(index)

    # Shuffle within contiguous episode blocks, then rotate by half the split.
    # Only a block larger than half can overlap itself. For a single episode,
    # preserve temporal order so the rotation picks distant frames instead.
    rng = random.Random(seed)
    blocks = list(groups.values())
    if len(blocks) > 1:
        rng.shuffle(blocks)
        for block in blocks:
            rng.shuffle(block)
    order = [index for block in blocks for index in block]
    offset = len(order) // 2
    donors = [0] * len(order)
    for i, index in enumerate(order):
        donors[index] = order[(i + offset) % len(order)]
    return donors


class ConditioningProbe:
    """Compare three predictions for each sequential validation frame at fixed noise and τ."""

    def __init__(self, *, subset, seed, device):
        self.subset = subset
        episodes = [subset.dataset.episode[i] for i in subset.indices]
        self.donors = donor_indices(episodes=episodes, seed=seed)
        self.offset = 0
        self.losses = {}
        self.by_tau = {}
        for name in ("correct", *MODALITIES):
            self.losses[name] = EpochMSE(device)
            self.by_tau[name] = EpochDiagnostics(groups=TAU_GROUPS, device=device)

    def _donor_batch(self, size):
        """Fetch only the donor observations, including for a short final batch."""
        indices = self.donors[self.offset:self.offset + size]
        self.offset += size
        keys = ("cameras", "robot_states")
        rows = []
        for index in indices:
            sample = self.subset[index]
            rows.append({key: sample[key] for key in keys})
        return default_collate(rows)

    @torch.no_grad()
    def predict(
        self,
        *,
        model,
        normalizer,
        batch,
        robot_states,
        cam_obs,
        noisy_actions,
        tau,
        is_padded,
        target):
        """Return the usual baseline, measuring each intervention against identical targets."""
        donor = self._donor_batch(len(tau))
        device = tau.device
        _, other_states = normalizer.normalize(
            robot_states=donor["robot_states"], actions_padded=batch["actions"]
        )
        other_views = tuple(donor["cameras"][key].to(device) for key in CAMERA_OBS_KEYS)
        shared = {"noisy_actions": noisy_actions, "tau": tau, "is_padded": is_padded}

        # Reuse the original VLM encoding for the state-only intervention. For camera
        # swaps, re-encode both donor views with the original language instruction.
        tokens, mask = model.encode_observations(instructions=batch["instructions"], cam_obs=cam_obs)
        context = {"vlm_tokens": tokens, "vlm_key_padding_mask": mask}
        correct = model.action_expert(robot_states=robot_states, **context, **shared)
        state = model.action_expert(robot_states=other_states.to(device), **context, **shared)
        camera = model(
            instructions=batch["instructions"], cam_obs=other_views, robot_states=robot_states, **shared
        )
        for name, prediction in (("correct", correct), ("camera", camera), ("state", state)):
            errors = (prediction - target).square()
            valid = errors[~is_padded]
            self.losses[name].update(loss=valid.mean(), elements=valid.numel())
            self.by_tau[name].update(squared_errors=errors, tau=tau, is_padded=is_padded)
        return correct

    def compute(self):
        """Report paired masked MSEs and shuffled-minus-correct gaps, including by τ."""
        if not self.donors:
            return {}
        baseline = self.losses["correct"].mean()
        reference = self.by_tau["correct"].compute()["tau"]
        metrics = {"conditioning/correct_loss": baseline}
        for name in MODALITIES:
            shuffled = self.losses[name].mean()
            metrics[f"conditioning/{name}/shuffled_loss"] = shuffled
            metrics[f"conditioning/{name}/loss_gap"] = shuffled - baseline
            for bucket, value in self.by_tau[name].compute()["tau"].items():
                metrics[f"conditioning/{name}/tau/{bucket}"] = value - reference[bucket]
        return metrics
