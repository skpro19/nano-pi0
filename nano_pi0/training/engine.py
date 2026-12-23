"""Training and validation loops for one pass over a dataloader."""

import torch

from nano_pi0.training.logging import log_step
from nano_pi0.training.loss import flow_matching_loss
from nano_pi0.training.metrics import EpochMSE, expert_grad_norm


def train_one_epoch(
    *,
    model,
    optimizer,
    normalizer,
    dataloader,
    device,
    global_step,
    writer,
    log_interval,
    diagnostics=None):
    """Run one training pass and return its loss and completed update count."""
    model.train()
    metric = EpochMSE(device)
    for batch in dataloader:
        optimizer.zero_grad()
        loss, elements = flow_matching_loss(
            model=model,
            normalizer=normalizer,
            batch=batch,
            device=device,
            diagnostics=diagnostics,
        )
        loss.backward()

        # Measure gradients before the update, only on reporting steps.
        report = writer is not None and (global_step + 1) % log_interval == 0
        if report:
            grad_norm = expert_grad_norm(model.action_expert)

        optimizer.step()
        global_step += 1
        metric.update(loss=loss, elements=elements)
        if report:
            log_step(
                writer=writer,
                step=global_step,
                loss=loss.item(),
                lr=optimizer.param_groups[0]["lr"],
                grad_norm=grad_norm.item(),
            )

    return metric.mean(), global_step


@torch.no_grad()
def validate(
    *,
    model,
    normalizer,
    dataloader,
    device,
    seed: int,
    diagnostics=None,
    conditioning=None):
    """Compare epochs with the same noise and flow times in eval mode."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    metric = EpochMSE(device)
    for batch in dataloader:
        loss, elements = flow_matching_loss(
            model=model,
            normalizer=normalizer,
            batch=batch,
            device=device,
            noise_generator=generator,
            diagnostics=diagnostics,
            conditioning=conditioning,
        )
        metric.update(loss=loss, elements=elements)
    return metric.mean()
