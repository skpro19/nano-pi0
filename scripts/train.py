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

from nano_pi0.nano_pi0 import NanoPi0, VlmMetadata
from nano_pi0.training.checkpoint import CheckpointRun
from nano_pi0.training.config import (
    CONFIG_PATH,
    dataset_paths,
    feature_cache_path,
    load_config,
)
from nano_pi0.training.data import build_data, dataset_digest, prepare_train_iterator
from nano_pi0.training.features import (
    FeatureCache,
    dataset_from_loader,
    model_metadata,
)
from nano_pi0.training.resident import ResidentData
from nano_pi0.training.resume import read_training_checkpoint, restore_rng
from nano_pi0.training.sampler import prepare_index_batches
from nano_pi0.training.engine import train_step, validate
from nano_pi0.training.logging import log_summary, tensorboard_writer
from nano_pi0.training.rollout import evaluate_rollouts, summarize_rollouts
from nano_pi0.training.metrics import EpochMSE
from nano_pi0.training.tracking import wandb_writer


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the training config path into a dedicated CLI entry point."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--resume", type=Path, help="Resume from an interrupted run's latest.pt")
    return parser.parse_args(argv)


def train(*, config_path=CONFIG_PATH, resume=None):
    """Prepare one experiment and run its step schedule."""
    config = load_config(path=config_path)
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    run_training(config=config, device=torch.device("cuda"), resume=resume)


def run_training(*, config, device, resume=None):
    """Start or resume training up to the configured absolute step limit."""
    state = read_training_checkpoint(path=resume, config=config) if resume is not None else None
    validation = config["validation"]
    random.seed(config["seed"])
    np.random.seed(config["seed"] % (2**32))
    torch.manual_seed(config["seed"])
    train_loader, val_loader, normalizer = build_data(config)
    feature_cache = None
    resident = None
    if config["vlm_feature_cache"]["enabled"]:
        full_dataset = dataset_from_loader(loader=train_loader)
        feature_cache = FeatureCache.load(
            directory=feature_cache_path(config["vlm_feature_cache"]),
            expected_dataset_digest=dataset_digest(dataset=full_dataset),
        )
        manifest_model = feature_cache.manifest["model"]
        if manifest_model["vlm_revision"] != config["vlm"]["revision"]:
            raise ValueError("Cached features do not match configured vlm.revision")
        metadata = VlmMetadata(
            model_path=manifest_model["vlm_id"],
            revision=manifest_model["vlm_revision"],
            d_vlm=manifest_model["d_vlm"],
        )
        model = NanoPi0(
            vlm_revision=config["vlm"]["revision"],
            vlm=metadata,
            **config["model"],
        ).to(device)
        if model_metadata(model=model) != manifest_model:
            raise ValueError("Cached features do not match model metadata")
        if config["vlm_feature_cache"]["gpu_resident"]:
            resident = ResidentData(
                dataset=full_dataset,
                cache=feature_cache,
                normalizer=normalizer,
                device=device,
                train_dataset=train_loader.dataset,
                validation_dataset=val_loader.dataset if val_loader is not None else None,
            )
        print(
            f"Using feature cache {feature_cache.identity['artifact_id'][:12]} "
            f"({feature_cache.manifest['sample_count']} rows)"
            + (" on device" if resident is not None else "")
        )
    else:
        model = NanoPi0(
            vlm_revision=config["vlm"]["revision"],
            **config["model"],
        ).to(device)
    optimizer = torch.optim.Adam(model.action_expert.parameters(), lr=config["learning_rate"])
    train_metric = EpochMSE(device)
    run = CheckpointRun(
        config=config,
        optimizer=optimizer,
        train_metric=train_metric,
        feature_identity=feature_cache.identity if feature_cache is not None else None,
        resume_state=state,
        model=model,
        normalizer=normalizer,
        train_loader=train_loader,
        val_loader=val_loader,
    )
    print(f"Run {run.run_id}: starting at step {run.global_step}")
    rollout = config["rollout"]
    report_interval = validation["every_n_steps"]
    iterator = None
    training_seconds = 0.0
    log_interval = config["log_every_n_steps"]
    window_start = run.global_step
    with (
        tensorboard_writer(
            settings=config["tensorboard"],
            # Rollout metrics share the validation stream, even without offline loss.
            has_validation=val_loader is not None or rollout["enabled"],
            run_id=run.run_id,
        ) as tensorboard,
        wandb_writer(config=config, run_id=run.run_id, tensorboard=tensorboard, resume_state=state) as tracking,
    ):
        writer = tracking if tracking is not None else tensorboard
        # Initialization (including the SDK) must not consume the restored RNG stream.
        if state is not None:
            restore_rng(state["rng_state"])
            if run.rollout_pending:
                _finish_rollout(
                    run=run, device=device, writer=writer, tracking=tracking,
                    train_loss=state["train_loss"], val_loss=state["val_loss"],
                )
            if tracking is not None:
                tracking.commit()
            del state
        pre_normalized = resident is not None
        while run.global_step < config["num_steps"]:
            # Include iterator startup and epoch transitions in the training timing window.
            started = perf_counter()
            if iterator is None or run.global_step % len(train_loader) == 0:
                if resident is not None:
                    iterator = prepare_index_batches(
                        sampler=train_loader.sampler,
                        batch_size=config["batch_size"],
                        drop_last=config["drop_last"],
                        global_step=run.global_step,
                    )
                else:
                    iterator = prepare_train_iterator(
                        loader=train_loader,
                        global_step=run.global_step,
                    )
            next_batch = next(iterator)
            if resident is not None:
                batch = resident.train_batch(positions=next_batch)
            else:
                batch = next_batch

            loss, elements, run.global_step = train_step(
                model=model,
                optimizer=optimizer,
                normalizer=normalizer,
                batch=batch,
                device=device,
                global_step=run.global_step,
                writer=writer,
                log_interval=log_interval,
                feature_cache=feature_cache,
                pre_normalized=pre_normalized,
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
                    speed = (step - window_start) / training_seconds
                    writer.train.add_scalar("perf/train_steps_per_sec", speed, step)
                    window_start = step
                    training_seconds = 0.0

            train_loss = None
            val_loss = None
            if report:
                train_loss = train_metric.mean()
                # Save the accumulator for the next step, not the completed reporting window.
                train_metric.reset()
                # Only report validation results computed during this interval.
                if val_loader is not None and step % validation["every_n_steps"] == 0:
                    validation_source = (
                        resident.validation_batches(batch_size=config["batch_size"])
                        if resident is not None
                        else val_loader
                    )
                    val_loss = validate(
                        model=model,
                        normalizer=normalizer,
                        dataloader=validation_source,
                        device=device,
                        seed=config["seed"],
                        feature_cache=feature_cache,
                        pre_normalized=pre_normalized,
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
                    rollout_pending=rollout_due,
                    pending_metrics=tracking.pending if tracking else {},
                )

            # Rollout selection is independent of validation loss and periodic saves.
            if rollout_due:
                _finish_rollout(
                    run=run, device=device, writer=writer, tracking=tracking,
                    train_loss=train_loss, val_loss=val_loss,
                )
            # Publish the checkpoint before sending this step's complete metric row.
            if tensorboard is not None and (report or rollout_due):
                tensorboard.flush()
            if tracking is not None:
                tracking.commit()


def _finish_rollout(
    *,
    run,
    device,
    writer,
    tracking,
    train_loss,
    val_loss):
    """Score a completed optimizer step from configured tasks, including resume recovery."""
    step = run.global_step
    started = perf_counter()
    load_vlm = getattr(run.model, "load_vlm", None)
    if callable(load_vlm):
        load_vlm()
    task_files = dataset_paths(run.config["dataset"])
    trials = evaluate_rollouts(
        model=run.model, normalizer=run.normalizer, device=device,
        task_files=task_files, settings=run.config["rollout"],
    )
    duration = perf_counter() - started
    summary = summarize_rollouts(trials=trials)
    score = summary["overall"]["success_rate"]
    print(f"Step {step}: rollout success {score:.1%}")
    if writer is not None:
        writer.val.add_scalar("perf/rollout_duration_sec", duration, step)
        writer.val.add_scalar("rollout/overall/success_rate", score, step)
        for task, metrics in summary["per_task"].items():
            writer.val.add_scalar(f"rollout/{task}/success_rate", metrics["success_rate"], step)
    if run.settings["enabled"]:
        run.save_step(
            step=step,
            train_loss=train_loss if train_loss is not None else run.train_metric.mean(),
            val_loss=val_loss,
            success_rate=score,
            pending_metrics=tracking.pending if tracking else {},
        )


if __name__ == "__main__":
    args = parse_args()
    train(config_path=args.config, resume=args.resume)
