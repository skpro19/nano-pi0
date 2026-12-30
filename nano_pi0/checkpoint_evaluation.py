"""Serial post-training checkpoint scoring with durable local records."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from nano_pi0.inference import load_policy
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.logging import tensorboard_writer
from nano_pi0.training.rollout import evaluate_rollouts, summarize_rollouts
from nano_pi0.training.tracking import wandb_writer

EVALUATION_ROLLOUT_KEYS = (
    "trials_per_task",
    "num_envs",
    "batch_size",
    "max_env_steps",
    "execute_action_steps",
    "seed",
)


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


def _validate_checkpoints(*, checkpoint_paths, seed: int | None):
    """Load all checkpoint headers and require a matched evaluation protocol."""
    if not checkpoint_paths:
        raise ValueError("At least one checkpoint path is required")
    paths = [Path(path) for path in checkpoint_paths]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Checkpoint paths must be unique")
    entries = []
    for path in paths:
        state = read_checkpoint(path)
        settings = _protocol_settings(config=state["config"], seed=seed)
        entries.append({"path": path, "state": state, "protocol": settings})
    first = entries[0]
    for entry in entries[1:]:
        state = entry["state"]
        baseline = first["state"]
        if entry["protocol"] != first["protocol"]:
            raise ValueError("Checkpoints have different rollout evaluation protocols")
        if state["model_identity"] != baseline["model_identity"]:
            raise ValueError("Checkpoints have different model identities")
        for section in ("dataset", "model", "vlm"):
            if state["config"].get(section) != baseline["config"].get(section):
                raise ValueError(f"Checkpoints have different {section} settings")
    return entries


def _log_metrics(*, writer, summary: dict, step: int, duration: float) -> None:
    """Write checkpoint evaluation scalars to the active TensorBoard/W&B stream."""
    if writer is None:
        return
    writer.train.add_scalar("eval/overall/success_rate", summary["overall"]["success_rate"], step)
    writer.train.add_scalar("eval/overall/successes", summary["overall"]["successes"], step)
    writer.train.add_scalar("eval/overall/trials", summary["overall"]["trials"], step)
    writer.train.add_scalar("perf/eval_duration_sec", duration, step)
    for task, metrics in summary["per_task"].items():
        writer.train.add_scalar(f"eval/{task}/success_rate", metrics["success_rate"], step)
        writer.train.add_scalar(f"eval/{task}/successes", metrics["successes"], step)
        writer.train.add_scalar(f"eval/{task}/trials", metrics["trials"], step)


def evaluate_checkpoints(
    *,
    checkpoint_paths,
    output_dir: Path,
    device: torch.device,
    run_id: str | None = None,
    seed: int | None = None,
    log_metrics: bool = True) -> dict:
    """Score checkpoints serially, persist local JSONL/JSON records and log metrics."""
    entries = _validate_checkpoints(checkpoint_paths=checkpoint_paths, seed=seed)
    if run_id is None:
        run_id = "eval-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("run_id must be a safe single path segment")
    output_dir = Path(output_dir)
    run_dir = output_dir / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Evaluation run directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    trials_path = run_dir / "trials.jsonl"
    results_path = run_dir / "results.json"
    config = entries[0]["state"]["config"]
    protocol = entries[0]["protocol"]
    created_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "run_id": run_id,
        "created_at": created_at,
        "checkpoints": [
            {
                "path": str(entry["path"]),
                "filename": entry["path"].name,
                "step": entry["state"]["global_step"],
                "checkpoint_run_id": entry["state"].get("run_id"),
                "sha256": _sha256_file(path=entry["path"]),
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

    tensorboard_settings = (
        config["tensorboard"]
        if log_metrics
        else {"enabled": False, "log_dir": str(run_dir / "tensorboard")}
    )
    wandb_config = (
        config
        if log_metrics
        else {"wandb": {"enabled": False, "project": config.get("wandb", {}).get("project", "nano-pi0")}}
    )
    with (
        tensorboard_writer(
            settings=tensorboard_settings,
            has_validation=False,
            run_id=run_id,
        ) as tensorboard,
        wandb_writer(
            config=wandb_config,
            run_id=run_id,
            tensorboard=tensorboard,
            resume_state=None,
        ) as tracking,
    ):
        writer = tracking if tracking is not None else tensorboard
        for index, entry in enumerate(entries):
            checkpoint_path = entry["path"]
            state = entry["state"]
            digest = _sha256_file(path=checkpoint_path)
            step = state["global_step"]
            policy = load_policy(ckpt_path=checkpoint_path, device=device)
            try:
                started = perf_counter()
                trials = evaluate_rollouts(
                    model=policy["model"],
                    normalizer=policy["normalizer"],
                    device=device,
                    task_files=policy["task_files"],
                    settings=protocol,
                )
                duration = perf_counter() - started
            finally:
                del policy
                if device.type == "cuda":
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
            _log_metrics(
                writer=writer,
                summary=summary,
                step=step,
                duration=duration,
            )
            if tracking is not None:
                tracking.commit()
            if tensorboard is not None:
                tensorboard.flush()
    return {"run_id": run_id, "run_dir": str(run_dir), "results": results}
