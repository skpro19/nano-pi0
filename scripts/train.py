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
from nano_pi0.training.engine import train_one_epoch, validate
from nano_pi0.training.logging import log_epoch, tensorboard_writer


def train(*, config_path=CONFIG_PATH):
    """Prepare one experiment and run its epoch schedule."""
    config = load_config(path=config_path)
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    run_training(config=config, device=torch.device("cuda"))


def run_training(*, config, device):
    """Restore the experiment before starting its remaining complete epochs."""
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
    print(f"Run {run.run_id}: starting epoch {run.start_epoch} at step {run.global_step}")
    # Skip diagnostic reductions entirely when there is no logging destination.
    diagnostics = config.get("diagnostics", {}) if logging["enabled"] else {}
    groups = diagnostic_groups(diagnostics)
    probe_settings = diagnostics.get("conditioning", {})
    probe_enabled = probe_settings.get("enabled", False) and val_loader is not None
    with tensorboard_writer(
        settings=logging,
        has_validation=val_loader is not None,
        run_id=run.run_id,
        conditioning_enabled=probe_enabled,
    ) as writer:
        for epoch in range(run.start_epoch, config["epochs"] + 1):
            train_diagnostics = EpochDiagnostics(groups=groups, device=device) if groups else None
            train_loss, run.global_step = train_one_epoch(
                model=model,
                optimizer=optimizer,
                normalizer=normalizer,
                dataloader=train_loader,
                device=device,
                global_step=run.global_step,
                writer=writer,
                log_interval=logging["log_every_n_steps"],
                diagnostics=train_diagnostics,
            )

            # Only report validation results computed during this epoch.
            val_loss = None
            val_diagnostics = None
            conditioning = None
            if val_loader is not None and epoch % validation["every_n_epochs"] == 0:
                # Run interventions only on epochs scheduled for both diagnostics and validation.
                if probe_enabled and epoch % probe_settings["every_n_epochs"] == 0:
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
            log_epoch(
                writer=writer,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_diagnostics=train_diagnostics,
                val_diagnostics=val_diagnostics,
                conditioning=conditioning,
            )
            if writer is not None:
                writer.flush()
            run.save_epoch(epoch=epoch, train_loss=train_loss, val_loss=val_loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    args = parser.parse_args()
    train(config_path=args.config)
