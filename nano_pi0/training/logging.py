"""TensorBoard run setup and scalar reporting for training."""

from contextlib import contextmanager
from datetime import datetime

from nano_pi0.training.config import PROJECT_ROOT


@contextmanager
def tensorboard_writer(*, settings, has_validation: bool):
    """Open one timestamped run, or yield None without initializing TensorBoard."""
    if not settings["enabled"]:
        yield None
        return

    from torch.utils.tensorboard import SummaryWriter

    log_dir = PROJECT_ROOT / settings["log_dir"]
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    with SummaryWriter(log_dir=str(log_dir / run_name)) as writer:
        if has_validation:
            # TensorBoard accepts the custom chart layout only once per writer.
            writer.add_custom_scalars({
                "Loss": {
                    "Training and validation": [
                        "Multiline",
                        ["epoch/loss", "epoch/val_loss"],
                    ],
                },
            })
        yield writer


def log_step(*, writer, step, loss, lr, grad_norm):
    """Report a completed optimizer update using its global step."""
    writer.add_scalar("train/loss", loss, step)
    writer.add_scalar("train/learning_rate", lr, step)
    writer.add_scalar("train/grad_norm", grad_norm, step)


def log_epoch(*, writer, epoch, train_loss, val_loss):
    """Report epoch means without filling in skipped validation epochs."""
    if writer is None:
        return
    writer.add_scalar("epoch/loss", train_loss, epoch)
    if val_loss is not None:
        writer.add_scalar("epoch/val_loss", val_loss, epoch)
