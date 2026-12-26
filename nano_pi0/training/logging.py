"""TensorBoard run setup and scalar reporting for training."""

from contextlib import ExitStack, contextmanager

from nano_pi0.training.conditioning import MODALITIES, TAU_GROUPS
from nano_pi0.training.config import PROJECT_ROOT


class SplitWriters:
    """Keep split-specific event streams together for the training loop."""

    def __init__(self, *, train, val):
        self.train = train
        self.val = val

    def flush(self):
        """Publish both splits at the end of each epoch."""
        self.train.flush()
        if self.val is not None:
            self.val.flush()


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
    conditioning_enabled=False):
    """Time Series overlays identical tags from the train and val runs."""
    if not settings["enabled"]:
        yield None
        return

    from torch.utils.tensorboard import SummaryWriter

    run_dir = PROJECT_ROOT / settings["log_dir"] / run_id
    with ExitStack() as stack:
        train = stack.enter_context(SummaryWriter(log_dir=str(run_dir / "train")))
        val = None
        if has_validation:
            val = stack.enter_context(SummaryWriter(log_dir=str(run_dir / "val")))
            if conditioning_enabled:
                val.add_custom_scalars({"Conditioning sensitivity": _conditioning_charts()})
        yield SplitWriters(train=train, val=val)


def log_step(*, writer, step, loss, grad_norm):
    """Log loss and gradient norm at the completed optimizer step."""
    writer.train.add_scalar("train/loss", loss, step)
    writer.train.add_scalar("train/grad_norm", grad_norm, step)


def _log_summary(
    *,
    writer,
    index,
    scalar,
    train_loss,
    val_loss,
    train_diagnostics=None,
    val_diagnostics=None,
    conditioning=None):
    """Write interval means at one optimizer step without filling skipped checks."""
    if writer is None:
        return
    for stream, loss, diagnostics in (
        (writer.train, train_loss, train_diagnostics),
        (writer.val, val_loss, val_diagnostics),
    ):
        if loss is None:
            continue
        stream.add_scalar(scalar, loss, index)
        if diagnostics is not None:
            for group, means in diagnostics.compute().items():
                for label, value in means.items():
                    stream.add_scalar(f"{group}/{label}", value, index)

    if conditioning is not None:
        for tag, value in conditioning.compute().items():
            writer.val.add_scalar(tag, value, index)


def log_summary(
    *,
    writer,
    step,
    train_loss,
    val_loss,
    train_diagnostics=None,
    val_diagnostics=None,
    conditioning=None):
    """Report step-indexed interval means and optional validation diagnostics."""
    _log_summary(
        writer=writer,
        index=step,
        scalar="step/loss",
        train_loss=train_loss,
        val_loss=val_loss,
        train_diagnostics=train_diagnostics,
        val_diagnostics=val_diagnostics,
        conditioning=conditioning,
    )


def log_epoch(
    *,
    writer,
    epoch,
    train_loss,
    val_loss,
    train_diagnostics=None,
    val_diagnostics=None,
    conditioning=None):
    """Keep the legacy epoch-indexed scalar API available for older callers."""
    _log_summary(
        writer=writer,
        index=epoch,
        scalar="epoch/loss",
        train_loss=train_loss,
        val_loss=val_loss,
        train_diagnostics=train_diagnostics,
        val_diagnostics=val_diagnostics,
        conditioning=conditioning,
    )
