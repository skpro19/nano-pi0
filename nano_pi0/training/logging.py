"""TensorBoard run setup and scalar reporting for training."""

from contextlib import contextmanager

from nano_pi0.training.conditioning import MODALITIES, TAU_GROUPS
from nano_pi0.training.config import PROJECT_ROOT


def _chart_layout(*, groups, has_validation):
    """Pair the two split tags in each TensorBoard Custom Scalars chart."""
    layout = {}
    if has_validation:
        layout["Loss"] = {
            "Training and validation": ["Multiline", ["epoch/loss", "epoch/val_loss"]]
        }
    titles = {"tau": "Flow time", "component": "Action component", "horizon": "Action horizon"}
    splits = ("train", "val") if has_validation else ("train",)
    for group, labels in groups.items():
        charts = {}
        for label in labels:
            tags = [f"{group}/{split}/{label}" for split in splits]
            charts[label.replace("_to_", " – ")] = ["Multiline", tags]
        layout[titles[group]] = charts
    return layout


def _conditioning_charts():
    """Compare each shuffled loss against the same baseline, and pair the gap curves."""
    charts = {}
    for name in MODALITIES:
        tags = ["conditioning/correct_loss", f"conditioning/{name}/shuffled_loss"]
        charts[f"{name.title()} conditioning"] = ["Multiline", tags]
    gaps = [f"conditioning/{name}/loss_gap" for name in MODALITIES]
    charts["Loss gap"] = ["Multiline", gaps]
    for label in TAU_GROUPS["tau"]:
        tags = [f"conditioning/{name}/tau/{label}" for name in MODALITIES]
        charts["Gap at τ " + label.replace("_to_", " – ")] = ["Multiline", tags]
    return charts


@contextmanager
def tensorboard_writer(
    *,
    settings,
    has_validation: bool,
    run_id: str,
    groups=None,
    conditioning_enabled=False):
    """Open the shared run directory, or skip TensorBoard when disabled."""
    if not settings["enabled"]:
        yield None
        return

    from torch.utils.tensorboard import SummaryWriter

    log_dir = PROJECT_ROOT / settings["log_dir"]
    with SummaryWriter(log_dir=str(log_dir / run_id)) as writer:
        # Register the aggregate and diagnostic charts together, once per writer.
        layout = _chart_layout(groups=groups or {}, has_validation=has_validation)
        if has_validation and conditioning_enabled:
            layout["Conditioning sensitivity"] = _conditioning_charts()
        if layout:
            writer.add_custom_scalars(layout)
        yield writer


def log_step(*, writer, step, loss, lr, grad_norm):
    """Report a completed optimizer update using its global step."""
    writer.add_scalar("train/loss", loss, step)
    writer.add_scalar("train/learning_rate", lr, step)
    writer.add_scalar("train/grad_norm", grad_norm, step)


def log_epoch(
    *,
    writer,
    epoch,
    train_loss,
    val_loss,
    train_diagnostics=None,
    val_diagnostics=None,
    conditioning=None):
    """Report epoch means without filling in skipped validation epochs."""
    if writer is None:
        return
    writer.add_scalar("epoch/loss", train_loss, epoch)
    if val_loss is not None:
        writer.add_scalar("epoch/val_loss", val_loss, epoch)

    if conditioning is not None:
        for tag, value in conditioning.compute().items():
            writer.add_scalar(tag, value, epoch)

    for split, diagnostics in (("train", train_diagnostics), ("val", val_diagnostics)):
        if diagnostics is not None:
            for group, means in diagnostics.compute().items():
                for label, value in means.items():
                    writer.add_scalar(f"{group}/{split}/{label}", value, epoch)
