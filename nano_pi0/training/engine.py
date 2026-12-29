"""Training and validation loops for one pass over a dataloader."""

import torch

from nano_pi0.training.logging import log_step
from nano_pi0.training.loss import flow_matching_loss
from nano_pi0.training.metrics import EpochMSE, expert_grad_norm


def train_step(
    *,
    model,
    optimizer,
    normalizer,
    batch,
    device,
    global_step,
    writer,
    log_interval,
    feature_cache=None,
    pre_normalized=False):
    """Run one optimizer update and return its loss, target count and new step."""
    model.train()
    optimizer.zero_grad()
    loss, elements = flow_matching_loss(
        model=model,
        normalizer=normalizer,
        batch=batch,
        device=device,
        feature_cache=feature_cache,
        pre_normalized=pre_normalized,
    )
    loss.backward()

    # Measure gradients before the update, only on reporting steps.
    report = writer is not None and (global_step + 1) % log_interval == 0
    if report:
        grad_norm = expert_grad_norm(model.action_expert)

    optimizer.step()
    global_step += 1
    if report:
        log_step(
            writer=writer,
            step=global_step,
            loss=loss.item(),
            grad_norm=grad_norm.item(),
        )
    return loss.detach(), elements, global_step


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
    feature_cache=None,
    pre_normalized=False):
    """Run one full pass and return its mean loss and completed update count."""
    metric = EpochMSE(device)
    for batch in dataloader:
        loss, elements, global_step = train_step(
            model=model,
            optimizer=optimizer,
            normalizer=normalizer,
            batch=batch,
            device=device,
            global_step=global_step,
            writer=writer,
            log_interval=log_interval,
            feature_cache=feature_cache,
            pre_normalized=pre_normalized,
        )
        metric.update(loss=loss, elements=elements)

    return metric.mean(), global_step


@torch.no_grad()
def validate(
    *,
    model,
    normalizer,
    dataloader,
    device,
    seed: int,
    feature_cache=None,
    pre_normalized=False):
    """Compare checkpoints with the same noise and flow times in eval mode."""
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
            feature_cache=feature_cache,
            pre_normalized=pre_normalized,
        )
        metric.update(loss=loss, elements=elements)
    return metric.mean()
