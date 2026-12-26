"""Train Nano Pi 0 on LIBERO action chunks."""

import argparse
from pathlib import Path
import random
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.training.checkpoint import CheckpointRun, load_checkpoint
from nano_pi0.training.conditioning import ConditioningProbe
from nano_pi0.training.config import CONFIG_PATH, load_config
from nano_pi0.training.data import build_data
from nano_pi0.training.diagnostics import EpochDiagnostics, diagnostic_groups
from nano_pi0.training.engine import train_step, validate
from nano_pi0.training.logging import log_summary, tensorboard_writer
from nano_pi0.training.rollout import evaluate_rollouts
from nano_pi0.training.metrics import EpochMSE


def train(*, config_path=CONFIG_PATH):
    """Prepare one experiment and run its step schedule."""
    config = load_config(path=config_path)
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    run_training(config=config, device=torch.device("cuda"))


def run_training(*, config, device):
    """Restore the experiment and run until the configured optimizer step."""
    validation = config["validation"]
    logging = config["tensorboard"]
    checkpoint = load_checkpoint(config)
    random.seed(config["seed"])
    np.random.seed(config["seed"] % (2**32))
    torch.manual_seed(config["seed"])
    train_loader, val_loader, normalizer = build_data(config, checkpoint=checkpoint)
    # Pin fresh runs to the configured snapshot and keep resumed runs on the trained one.
    if checkpoint is not None:
        revision = checkpoint["model_identity"]["vlm_revision"]
        if config["vlm"]["revision"] != revision:
            raise ValueError("vlm.revision must match the resumed checkpoint")
    else:
        revision = config["vlm"]["revision"]
    model = NanoPi0(vlm_revision=revision).to(device)
    optimizer = torch.optim.Adam(model.action_expert.parameters(), lr=config["learning_rate"])
    run = CheckpointRun(
        config=config,
        model=model,
        optimizer=optimizer,
        normalizer=normalizer,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint=checkpoint,
    )
    del checkpoint  # Release the CPU copy of the restored weights and Adam buffers.
    print(f"Run {run.run_id}: starting at step {run.global_step}")
    # Skip diagnostic reductions entirely when there is no logging destination.
    diagnostics = config["diagnostics"] if logging["enabled"] else {}
    groups = diagnostic_groups(diagnostics)
    probe_settings = diagnostics.get("conditioning", {})
    probe_enabled = probe_settings.get("enabled", False) and val_loader is not None
    rollout = config["rollout"]
    report_interval = validation["every_n_steps"]
    train_metric = EpochMSE(device)
    train_diagnostics = EpochDiagnostics(groups=groups, device=device) if groups else None
    iterator = None
    # Recreate the interrupted pass and fast-forward past already-completed batches.
    if run.batches_in_epoch:
        iterator = iter(train_loader)
        for _ in range(run.batches_in_epoch):
            next(iterator)
        run.finish_replay()
    with tensorboard_writer(
        settings=logging,
        has_validation=val_loader is not None,
        run_id=run.run_id,
        conditioning_enabled=probe_enabled,
    ) as writer:
        while run.global_step < config["num_steps"]:
            if iterator is None:
                run.begin_epoch()
                iterator = iter(train_loader)
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = None
                continue

            loss, elements, run.global_step = train_step(
                model=model,
                optimizer=optimizer,
                normalizer=normalizer,
                batch=batch,
                device=device,
                global_step=run.global_step,
                writer=writer,
                log_interval=logging["log_every_n_steps"],
                diagnostics=train_diagnostics,
            )
            run.record_batch()
            train_metric.update(loss=loss, elements=elements)

            step = run.global_step
            report = step % report_interval == 0 or step == config["num_steps"]
            train_loss = None
            val_loss = None
            val_diagnostics = None
            conditioning = None
            if report:
                train_loss = train_metric.mean()
                # Only report validation results computed during this interval.
                if val_loader is not None and step % validation["every_n_steps"] == 0:
                    # Run interventions only on steps scheduled for both diagnostics and validation.
                    if probe_enabled and step % probe_settings["every_n_steps"] == 0:
                        conditioning = ConditioningProbe(
                            subset=val_loader.dataset, seed=config["seed"], device=device
                        )
                    if groups:
                        val_diagnostics = EpochDiagnostics(groups=groups, device=device)
                    val_loss = validate(
                        model=model,
                        normalizer=normalizer,
                        dataloader=val_loader,
                        device=device,
                        seed=config["seed"],
                        diagnostics=val_diagnostics,
                        conditioning=conditioning,
                    )
                log_summary(
                    writer=writer,
                    step=step,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    train_diagnostics=train_diagnostics,
                    val_diagnostics=val_diagnostics,
                    conditioning=conditioning,
                )

            # Rollout selection is independent of validation loss and periodic saves.
            success_rate = None
            if rollout["enabled"] and step % rollout["every_n_steps"] == 0:
                metrics = evaluate_rollouts(
                    model=model,
                    normalizer=normalizer,
                    device=device,
                    subset=val_loader.dataset,
                    settings=rollout,
                )
                success_rate = metrics["success_rate"]
                print(f"Step {step}: rollout success {success_rate:.1%}")
                if writer is not None:
                    for name, value in metrics.items():
                        writer.val.add_scalar(f"rollout/{name}", value, step)
            if writer is not None and (report or success_rate is not None):
                writer.flush()

            save_cadence = step % config["checkpoint"]["save_every_n_steps"] == 0
            save_final = step == config["num_steps"]
            if config["checkpoint"]["enabled"] and (report or success_rate is not None or save_cadence or save_final):
                run.save_step(
                    step=step,
                    train_loss=train_loss if train_loss is not None else train_metric.mean(),
                    val_loss=val_loss,
                    success_rate=success_rate,
                )
            if report:
                train_metric = EpochMSE(device)
                train_diagnostics = EpochDiagnostics(groups=groups, device=device) if groups else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args()
    train(config_path=args.config)
