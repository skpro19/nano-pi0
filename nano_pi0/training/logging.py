"""TensorBoard run setup and scalar reporting for training."""

from contextlib import ExitStack, contextmanager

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


@contextmanager
def tensorboard_writer(*, settings, has_validation: bool, run_id: str):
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
        yield SplitWriters(train=train, val=val)


def log_step(*, writer, step, loss, grad_norm):
    """Log loss and gradient norm at the completed optimizer step."""
    writer.train.add_scalar("train/loss", loss, step)
    writer.train.add_scalar("train/grad_norm", grad_norm, step)


def _log_summary(*, writer, index, scalar, train_loss, val_loss):
    """Write interval means at one optimizer step without filling skipped checks."""
    if writer is None:
        return
    for stream, loss in ((writer.train, train_loss), (writer.val, val_loss)):
        if loss is None:
            continue
        stream.add_scalar(scalar, loss, index)


def log_summary(*, writer, step, train_loss, val_loss):
    """Report step-indexed interval means."""
    _log_summary(
        writer=writer,
        index=step,
        scalar="step/loss",
        train_loss=train_loss,
        val_loss=val_loss,
    )


def log_epoch(*, writer, epoch, train_loss, val_loss):
    """Keep the legacy epoch-indexed scalar API available for older callers."""
    _log_summary(
        writer=writer,
        index=epoch,
        scalar="epoch/loss",
        train_loss=train_loss,
        val_loss=val_loss,
    )
