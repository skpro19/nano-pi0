"""Serial post-training checkpoint scoring with durable local records."""

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from nano_pi0.checkpoint_selection import evaluation_snapshots, select_checkpoint
from nano_pi0.inference import load_policy
from nano_pi0.rollout_parallel import RolloutPool
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.config import PROJECT_ROOT
from nano_pi0.training.logging import tensorboard_writer
from nano_pi0.training.rollout import evaluate_rollouts, summarize_rollouts
from nano_pi0.training.tracking import wandb_writer

EVALUATION_ROLLOUT_KEYS = (
    "trials_per_task",
    "num_envs",
    "batch_size",
    "max_env_steps",
    "execute_action_steps",
    "num_action_steps",
    "seed",
)
CHECKPOINT_FILENAME = re.compile(r"^step_(\d{8})\.pt$")
_UNSET = object()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(*, path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(
            json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_json_lines(*, path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _protocol_settings(*, config: dict, seed: int | None) -> dict:
    rollout = config.get("rollout")
    if not isinstance(rollout, dict):
        raise ValueError("Checkpoint config is missing rollout settings")
    missing = [key for key in EVALUATION_ROLLOUT_KEYS if key not in rollout]
    if missing:
        raise ValueError(f"Checkpoint rollout settings missing key(s): {', '.join(missing)}")
    settings = {key: rollout[key] for key in EVALUATION_ROLLOUT_KEYS}
    if seed is not None:
        settings["seed"] = seed
    return settings


def _validate_run_id(*, run_id) -> None:
    """Require one safe path segment before joining it into output/checkpoint paths."""
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("run_id must be a safe single path segment")


def _validate_checkpoints(*, checkpoint_paths, seed: int | None):
    """Validate one checkpoint at a time, keeping only lightweight metadata in memory."""
    if not checkpoint_paths:
        raise ValueError("At least one checkpoint path is required")
    paths = [Path(path) for path in checkpoint_paths]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Checkpoint paths must be unique")
    entries = []
    baseline = None
    for path in paths:
        state = read_checkpoint(path)
        settings = _protocol_settings(config=state["config"], seed=seed)
        current = {
            "protocol": settings,
            "model_identity": state["model_identity"],
            "config": state["config"],
        }
        if baseline is None:
            baseline = current
        else:
            if settings != baseline["protocol"]:
                raise ValueError("Checkpoints have different rollout evaluation protocols")
            if current["model_identity"] != baseline["model_identity"]:
                raise ValueError("Checkpoints have different model identities")
            for section in ("dataset", "model", "vlm"):
                if current["config"].get(section) != baseline["config"].get(section):
                    raise ValueError(f"Checkpoints have different {section} settings")
        entries.append({
            "path": path,
            "protocol": settings,
            "state": {
                "global_step": state["global_step"],
                "run_id": state.get("run_id"),
                "config": state["config"],
            },
        })
        del state
    return entries


def _evaluation_metrics(*, summary: dict, duration: float) -> dict:
    """Build the flat scalar mapping shared by TensorBoard and W&B evaluation logging."""
    metrics = {
        "eval/overall/success_rate": summary["overall"]["success_rate"],
        "eval/overall/successes": summary["overall"]["successes"],
        "eval/overall/trials": summary["overall"]["trials"],
        "perf/eval_duration_sec": duration,
    }
    for task, values in summary["per_task"].items():
        metrics[f"eval/{task}/success_rate"] = values["success_rate"]
        metrics[f"eval/{task}/successes"] = values["successes"]
        metrics[f"eval/{task}/trials"] = values["trials"]
    return metrics


def _log_metrics(*, writer, summary: dict, step: int, duration: float) -> None:
    """Write checkpoint evaluation scalars to the active TensorBoard/W&B stream."""
    if writer is None:
        return
    for tag, value in _evaluation_metrics(summary=summary, duration=duration).items():
        writer.train.add_scalar(tag, value, step)


def _log_training_evaluation(*, tracking, tensorboard, summary: dict, step: int, duration: float) -> None:
    """Log scored metrics to the already-open training writers without mirroring."""
    # Match the original in-training rollout tags so existing dashboards can overlay runs.
    score = summary["overall"]["success_rate"]
    print(f"Step {step}: rollout success {score:.1%}", flush=True)
    metrics = {"rollout/overall/success_rate": score, "perf/rollout_duration_sec": duration}
    for task, values in summary["per_task"].items():
        metrics[f"rollout/{task}/success_rate"] = values["success_rate"]
    if tracking is not None:
        tracking.log_evaluation(step=step, metrics=metrics)
    if tensorboard is not None:
        for tag, value in metrics.items():
            tensorboard.train.add_scalar(tag, value, step)
        tensorboard.flush()


def evaluate_checkpoints(
    *,
    checkpoint_paths,
    output_dir: Path,
    device: torch.device,
    run_id: str | None = None,
    seed: int | None = None,
    log_metrics: bool = True,
    tracking=_UNSET,
    tensorboard=_UNSET,
    persistent_workers: bool = True,
    use_shared_memory: bool = True,
    reuse_vlm: bool | None = None,
    use_soft_reset: bool = True,
    sticky_task_routing: bool = True) -> dict:
    """Score checkpoints serially, persist local JSONL/JSON records and log metrics."""
    for name, value in (
        ("persistent_workers", persistent_workers),
        ("use_shared_memory", use_shared_memory),
        ("use_soft_reset", use_soft_reset),
        ("sticky_task_routing", sticky_task_routing),
    ):
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if reuse_vlm is not None and type(reuse_vlm) is not bool:
        raise ValueError("reuse_vlm must be a boolean")
    entries = _validate_checkpoints(checkpoint_paths=checkpoint_paths, seed=seed)
    if run_id is None:
        run_id = "eval-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    _validate_run_id(run_id=run_id)
    output_dir = Path(output_dir)
    run_dir = output_dir / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Evaluation run directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    trials_path = run_dir / "trials.jsonl"
    results_path = run_dir / "results.json"
    config = entries[0]["state"]["config"]
    protocol = entries[0]["protocol"]
    effective_reuse_vlm = config["rollout"]["reuse_vlm"] if reuse_vlm is None else reuse_vlm
    if type(effective_reuse_vlm) is not bool:
        raise ValueError("rollout.reuse_vlm must be a boolean")
    created_at = datetime.now(timezone.utc).isoformat()
    for entry in entries:
        entry["sha256"] = _sha256_file(path=entry["path"])
    manifest = {
        "run_id": run_id,
        "created_at": created_at,
        "checkpoints": [
            {
                "path": str(entry["path"]),
                "filename": entry["path"].name,
                "step": entry["state"]["global_step"],
                "checkpoint_run_id": entry["state"].get("run_id"),
                "sha256": entry["sha256"],
            }
            for entry in entries
        ],
        "protocol": protocol,
    }
    _atomic_write_json(path=run_dir / "manifest.json", value=manifest)
    results = {
        "run_id": run_id,
        "created_at": created_at,
        "protocol": protocol,
        "checkpoints": [],
    }
    _atomic_write_json(path=results_path, value=results)

    existing_writers = tracking is not _UNSET or tensorboard is not _UNSET
    tensorboard_settings = (
        config["tensorboard"]
        if log_metrics
        else {"enabled": False, "log_dir": str(run_dir / "tensorboard")}
    )
    wandb_config = (
        config
        if log_metrics
        else {
            "wandb": {
                "enabled": False,
                "project": config.get("wandb", {}).get("project", "nano-pi0"),
                "group": config.get("wandb", {}).get("group", "eval"),
            }
        }
    )
    with ExitStack() as stack:
        if existing_writers:
            active_tracking = None if tracking is _UNSET else tracking
            active_tensorboard = None if tensorboard is _UNSET else tensorboard
        else:
            active_tensorboard = stack.enter_context(tensorboard_writer(
                settings=tensorboard_settings,
                has_validation=False,
                run_id=run_id,
            ))
            active_tracking = stack.enter_context(wandb_writer(
                config=wandb_config,
                run_id=run_id,
                tensorboard=active_tensorboard,
                resume_state=None,
            ))
        writer = active_tracking if active_tracking is not None else active_tensorboard
        pool = None
        if persistent_workers:
            total_trials = len(config["dataset"]["tasks"]) * protocol["trials_per_task"]
            worker_width = min(protocol["num_envs"], max(1, total_trials))
            pool = stack.enter_context(RolloutPool(
                width=worker_width,
                settings=protocol,
                use_shared_memory=use_shared_memory,
                use_soft_reset=use_soft_reset,
            ))
        shared_vlm = None
        try:
            for index, entry in enumerate(entries):
                checkpoint_path = entry["path"]
                state = entry["state"]
                digest = entry["sha256"]
                step = state["global_step"]
                policy = (
                    load_policy(ckpt_path=checkpoint_path, device=device, vlm=shared_vlm)
                    if effective_reuse_vlm
                    else load_policy(ckpt_path=checkpoint_path, device=device)
                )
                if effective_reuse_vlm and shared_vlm is None:
                    shared_vlm = getattr(policy["model"], "vlm", None)
                try:
                    started = perf_counter()
                    trials = evaluate_rollouts(
                        model=policy["model"],
                        normalizer=policy["normalizer"],
                        device=device,
                        task_files=policy["task_files"],
                        settings=protocol,
                        pool=pool,
                        use_shared_memory=use_shared_memory,
                        use_soft_reset=use_soft_reset,
                        sticky_task_routing=sticky_task_routing,
                    )
                    duration = perf_counter() - started
                finally:
                    del policy
                    if device.type == "cuda" and shared_vlm is None:
                        torch.cuda.empty_cache()
                summary = summarize_rollouts(trials=trials)
                trial_records = [
                    {
                        **trial,
                        "evaluation_run_id": run_id,
                        "checkpoint_name": checkpoint_path.name,
                        "checkpoint_step": step,
                        "checkpoint_sha256": digest,
                        "checkpoint_run_id": state.get("run_id"),
                    }
                    for trial in trials
                ]
                filename = f"checkpoint-{index:03d}-step-{step:08d}-{digest[:12]}.json"
                checkpoint_record = {
                    "checkpoint": str(checkpoint_path),
                    "filename": checkpoint_path.name,
                    "checkpoint_run_id": state.get("run_id"),
                    "step": step,
                    "sha256": digest,
                    "protocol": protocol,
                    "duration_sec": duration,
                    "summary": summary,
                    "trials_file": f"checkpoints/{filename}",
                }
                _atomic_write_json(
                    path=run_dir / "checkpoints" / filename,
                    value={**checkpoint_record, "trials": trial_records},
                )
                _append_json_lines(path=trials_path, records=trial_records)
                results["checkpoints"].append(checkpoint_record)
                _atomic_write_json(path=results_path, value=results)
                if existing_writers:
                    if log_metrics:
                        _log_training_evaluation(
                            tracking=active_tracking,
                            tensorboard=active_tensorboard,
                            summary=summary,
                            step=step,
                            duration=duration,
                        )
                else:
                    _log_metrics(
                        writer=writer,
                        summary=summary,
                        step=step,
                        duration=duration,
                    )
                    if active_tracking is not None:
                        active_tracking.commit()
                    if active_tensorboard is not None:
                        active_tensorboard.flush()
        finally:
            if shared_vlm is not None:
                del shared_vlm
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return {"run_id": run_id, "run_dir": str(run_dir), "results": results}


def _training_run_checkpoint_paths(*, config: dict, run_id: str):
    """Select and validate the budgeted snapshots for one completed training run."""
    _validate_run_id(run_id=run_id)
    settings = config["checkpoint"]
    num_steps = config["num_steps"]
    interval = settings["save_every_n_steps"]
    checkpoint_dir = PROJECT_ROOT / settings["save_dir"] / run_id
    if not checkpoint_dir.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {checkpoint_dir}")
    candidates = []
    for path in checkpoint_dir.iterdir():
        match = CHECKPOINT_FILENAME.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        step = int(match.group(1))
        if not 1 <= step <= num_steps:
            raise ValueError(f"Checkpoint {path.name} step {step} is outside 1..{num_steps}")
        # CheckpointRun always publishes step 1 early; only score it when due by cadence or final.
        if step == 1 and 1 % interval != 0 and step != num_steps:
            continue
        candidates.append((step, path))
    candidates.sort(key=lambda item: item[0])
    if not any(step == num_steps for step, _ in candidates):
        raise ValueError(f"Missing final checkpoint for step {num_steps} in {checkpoint_dir}")
    paths = []
    # Apply the budget before reading any large checkpoint payloads.
    selected = evaluation_snapshots(
        snapshots=candidates, num_evaluations=config["rollout"]["num_evaluations"]
    )
    for step, path in selected:
        state = read_checkpoint(path)
        if state.get("run_id") != run_id:
            raise ValueError(
                f"Checkpoint {path.name} belongs to run {state.get('run_id')!r}, expected {run_id!r}"
            )
        if state.get("global_step") != step:
            raise ValueError(
                f"Checkpoint {path.name} global_step {state.get('global_step')!r} does not match {step}"
            )
        paths.append(path)
        del state
    return paths


def evaluate_training_run(*, config: dict, run_id: str, device: torch.device, tracking, tensorboard) -> dict:
    """Score a finished training run's saved snapshots and publish its best checkpoint record."""
    checkpoint_paths = _training_run_checkpoint_paths(config=config, run_id=run_id)
    result = evaluate_checkpoints(
        checkpoint_paths=checkpoint_paths,
        output_dir=PROJECT_ROOT / "outputs" / "evaluation",
        device=device,
        run_id=run_id,
        tracking=tracking,
        tensorboard=tensorboard,
    )
    selection = select_checkpoint(results=result["results"])
    best_checkpoint_path = Path(result["run_dir"]) / "best_checkpoint.json"
    _atomic_write_json(path=best_checkpoint_path, value=selection)
    return {
        **result,
        "selection": selection,
        "best_checkpoint": selection["selected"],
        "best_checkpoint_path": str(best_checkpoint_path),
    }
