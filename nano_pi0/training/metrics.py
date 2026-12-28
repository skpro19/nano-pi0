"""Metric accumulation and gradient-norm helpers."""

import torch
import torch.nn as nn


class EpochMSE:
    """Average squared error across all valid scalar action targets."""

    def __init__(self, device):
        self.total = torch.zeros((), device=device, dtype=torch.float64)
        self.count = 0

    def update(self, *, loss: torch.Tensor, elements: int):
        """Accumulate without retaining the batch's autograd graph."""
        self.total.add_(loss.detach(), alpha=elements)
        self.count += elements

    def reset(self):
        """Begin the next interval without replacing the checkpointed accumulator."""
        self.total.zero_()
        self.count = 0

    def mean(self):
        """Read the result once per epoch, not once per batch."""
        if not self.count:
            raise ValueError("Epoch contains no valid action targets")
        return self.total.item() / self.count


def expert_grad_norm(action_expert):
    """Compute the total norm of non-None action expert gradients."""
    gradients = [
        param.grad for param in action_expert.parameters()
        if param.grad is not None
    ]
    return nn.utils.get_total_norm(gradients)
