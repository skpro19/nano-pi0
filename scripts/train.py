"""Train Nano Pi 0 on LIBERO action chunks."""

import argparse
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.training.checkpoint import CheckpointRun
from nano_pi0.training.config import CONFIG_PATH, load_config
from nano_pi0.training.data import build_data
from nano_pi0.training.engine import train_step, validate
from nano_pi0.training.logging import log_summary, tensorboard_writer
from nano_pi0.training.rollout import evaluate_rollouts, summarize_rollouts
from nano_pi0.training.metrics import EpochMSE
from nano_pi0.training.tracking import wandb_writer


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the training config path into a dedicated CLI entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    return parser.parse_args(argv)


def train(*, config_path=CONFIG_PATH):
    """Prepare one experiment and run its step schedule."""
    config = load_config(path=config_path)
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    run_training(config=config, device=torch.device("cuda"))


def run_training(*, config, device):
    """Run one fresh experiment until the configured optimizer step."""
    validation = config["validation"]
    random.seed(config["seed"])
    np.random.seed(config["seed"] % (2**32))
    torch.manual_seed(config["seed"])
    train_loader, val_loader, normalizer = build_data(config)
    model = NanoPi0(vlm_revision=config["vlm"]["revision"], **config["model"]).to(device)
    optimizer = torch.optim.Adam(model.action_expert.parameters(), lr=config["learning_rate"])
    run = CheckpointRun(
        config=config,
        model=model,
        normalizer=normalizer,
        train_loader=train_loader,
        val_loader=val_loader,
    )
    print(f"Run {run.run_id}: starting at step {run.global_step}")
    rollout = config["rollout"]
    report_interval = validation["every_n_steps"]
    train_metric = EpochMSE(device)
    iterator = None
    training_seconds = 0.0
    log_interval = config["log_every_n_steps"]
    with (
        tensorboard_writer(
            settings=config["tensorboard"],
            has_validation=val_loader is not None,
            run_id=run.run_id,
        ) as tensorboard,
        wandb_writer(config=config, run_id=run.run_id, tensorboard=tensorboard) as tracking,
    ):
        writer = tracking if tracking is not None else tensorboard
        while run.global_step < config["num_steps"]:
            # Include iterator startup and epoch transitions in the training timing window.
            started = perf_counter()
            if iterator is None:
                iterator = iter(train_loader)
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)

            loss, elements, run.global_step = train_step(
                model=model,
                optimizer=optimizer,
                normalizer=normalizer,
                batch=batch,
                device=device,
                global_step=run.global_step,
                writer=writer,
                log_interval=log_interval,
            )
            train_metric.update(loss=loss, elements=elements)

            step = run.global_step
            report = step % report_interval == 0 or step == config["num_steps"]
            rollout_due = rollout["enabled"] and step % rollout["every_n_steps"] == 0
            checkpoint_enabled = config["checkpoint"]["enabled"]
            save_due = checkpoint_enabled and (report or step % config["checkpoint"]["save_every_n_steps"] == 0)
            if writer is not None:
                log_due = step % log_interval == 0
                # Finish queued work only at timing boundaries, not on every step.
                if device.type == "cuda" and (log_due or report or save_due or rollout_due):
                    torch.cuda.synchronize(device)
                training_seconds += perf_counter() - started
                if log_due:
                    writer.train.add_scalar("perf/train_steps_per_sec", log_interval / training_seconds, step)
                    training_seconds = 0.0

            train_loss = None
            val_loss = None
            if report:
                train_loss = train_metric.mean()
                # Only report validation results computed during this interval.
                if val_loader is not None and step % validation["every_n_steps"] == 0:
                    val_loss = validate(
                        model=model,
                        normalizer=normalizer,
                        dataloader=val_loader,
                        device=device,
                        seed=config["seed"],
                    )
                log_summary(
                    writer=writer,
                    step=step,
                    train_loss=train_loss,
                    val_loss=val_loss,
                )

            if save_due:
                # Publish a checkpoint before expensive rollout evaluation so backup discovery can start.
                run.save_step(
                    step=step,
                    train_loss=train_loss if train_loss is not None else train_metric.mean(),
                    val_loss=val_loss,
                    success_rate=None,
                )

            # Rollout selection is independent of validation loss and periodic saves.
            success_rate = None
            if rollout_due:
                rollout_started = perf_counter()
                trials = evaluate_rollouts(
                    model=model,
                    normalizer=normalizer,
                    device=device,
                    subset=val_loader.dataset,
                    settings=rollout,
                )
                rollout_seconds = perf_counter() - rollout_started
                summary = summarize_rollouts(trials=trials)
                success_rate = summary["overall"]["success_rate"]
                print(f"Step {step}: rollout success {success_rate:.1%}")
                if writer is not None:
                    writer.val.add_scalar("perf/rollout_duration_sec", rollout_seconds, step)
                    writer.val.add_scalar("rollout/overall/success_rate", success_rate, step)
                    for task, metrics in summary["per_task"].items():
                        writer.val.add_scalar(f"rollout/{task}/success_rate", metrics["success_rate"], step)

            if checkpoint_enabled and success_rate is not None:
                run.save_step(
                    step=step,
                    train_loss=train_loss if train_loss is not None else train_metric.mean(),
                    val_loss=val_loss,
                    success_rate=success_rate,
                )
            # Publish the checkpoint before sending this step's complete metric row.
            if tensorboard is not None and (report or success_rate is not None):
                tensorboard.flush()
            if tracking is not None:
                tracking.commit()
            if report:
                train_metric = EpochMSE(device)


if __name__ == "__main__":
    args = parse_args()
    train(config_path=args.config)
