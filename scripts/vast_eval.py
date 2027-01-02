#!/usr/bin/env python3
"""Evaluate or profile P0/P1/P2 rollouts for checkpoints from an existing S3 run."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.checkpoint_evaluation import evaluate_checkpoints
from nano_pi0.checkpoint_selection import (
    checkpoint_step_from_filename,
    evaluation_snapshots,
    select_checkpoint,
    select_evaluation_snapshots,
)
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.config import evaluation_protocol, load_config

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs/vast-eval"
PROFILE_CHECKPOINT_COUNT = 4
PROFILE_ARMS = (
    ("baseline", dict(persistent_workers=False, use_shared_memory=False, reuse_vlm=False, use_soft_reset=False, sticky_task_routing=False)),
    ("p1_workers", dict(persistent_workers=True, use_shared_memory=False, reuse_vlm=False, use_soft_reset=False, sticky_task_routing=False)),
    ("p1_shm", dict(persistent_workers=False, use_shared_memory=True, reuse_vlm=False, use_soft_reset=False, sticky_task_routing=False)),
    ("p1_vlm", dict(persistent_workers=False, use_shared_memory=False, reuse_vlm=True, use_soft_reset=False, sticky_task_routing=False)),
    ("p1_ws", dict(persistent_workers=True, use_shared_memory=True, reuse_vlm=False, use_soft_reset=False, sticky_task_routing=False)),
    ("p1_all", dict(persistent_workers=True, use_shared_memory=True, reuse_vlm=True, use_soft_reset=False, sticky_task_routing=False)),
    ("p2_soft_ordered", dict(persistent_workers=False, use_shared_memory=False, reuse_vlm=False, use_soft_reset=True, sticky_task_routing=False)),
    ("p2_soft_sticky", dict(persistent_workers=False, use_shared_memory=False, reuse_vlm=False, use_soft_reset=True, sticky_task_routing=True)),
    ("p1_p2", dict(persistent_workers=True, use_shared_memory=True, reuse_vlm=False, use_soft_reset=True, sticky_task_routing=True)),
    # Reversed-order repeats on the key arms to bound host-load drift on the same GPU.
    ("p1_p2_rev", dict(persistent_workers=True, use_shared_memory=True, reuse_vlm=False, use_soft_reset=True, sticky_task_routing=True)),
    ("p1_ws_rev", dict(persistent_workers=True, use_shared_memory=True, reuse_vlm=False, use_soft_reset=False, sticky_task_routing=False)),
    ("baseline_rev", dict(persistent_workers=False, use_shared_memory=False, reuse_vlm=False, use_soft_reset=False, sticky_task_routing=False)),
)


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse rollout-only Vast evaluation and P1/P2 profiling arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Training YAML config path")
    parser.add_argument(
        "--source-run-id",
        required=True,
        help="S3 checkpoint run ID under s3://<bucket>/checkpoints/<source-run-id>/",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory where the evaluation run folder is written",
    )
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        help="Evaluate only this exact step_XXXXXXXX.pt snapshot from the source run",
    )
    parser.add_argument(
        "--profile-rollouts",
        action="store_true",
        help="Run the full P0/P1/P2 ablation matrix instead of a single evaluation pass",
    )
    parser.add_argument(
        "--arm",
        help="Internal worker mode: execute one named profile arm and write arm-result.json",
    )
    parser.add_argument(
        "--arm-checkpoints",
        type=Path,
        help="Internal worker mode: JSON file listing local checkpoint paths for --arm",
    )
    parser.add_argument(
        "--arm-output",
        type=Path,
        help="Internal worker mode: directory for one arm's evaluation output",
    )
    args = parser.parse_args(argv)
    if args.checkpoint_step is not None:
        if args.checkpoint_step < 1:
            parser.error("--checkpoint-step must be a positive integer")
        if args.profile_rollouts:
            parser.error("--checkpoint-step cannot be combined with --profile-rollouts")
    return args


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(*, path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _validate_run_id(*, run_id: str) -> None:
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError(f"Invalid source run ID: {run_id!r}")


def _s3_settings() -> tuple[str, str]:
    bucket = os.environ.get("S3_BUCKET", "nano-pi0")
    region = os.environ.get("AWS_REGION", "ap-south-1")
    return bucket, region


def _list_s3_snapshots(
    *,
    source_run_id: str,
    checkpoint_step: int | None = None) -> list[tuple[int, str]]:
    """List step_XXXXXXXX.pt objects for source_run_id, optionally filtering to one step."""
    bucket, region = _s3_settings()
    prefix = f"s3://{bucket}/checkpoints/{source_run_id}/"
    result = subprocess.run(
        ["aws", "s3", "ls", prefix, "--region", region],
        capture_output=True,
        text=True,
        check=True,
    )
    snapshots = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        filename = parts[-1]
        try:
            step = checkpoint_step_from_filename(filename=filename)
        except ValueError:
            continue
        snapshots.append((step, filename))
    snapshots.sort(key=lambda item: item[0])
    if checkpoint_step is not None:
        selected = [item for item in snapshots if item[0] == checkpoint_step]
        if not selected:
            raise RuntimeError(
                f"Checkpoint step {checkpoint_step} not found at {prefix}")
        return selected
    if not snapshots:
        raise RuntimeError(f"No step_XXXXXXXX.pt checkpoints found at {prefix}")
    return snapshots


def _download_checkpoints(*, source_run_id: str, filenames: list[str], destination: Path) -> list[Path]:
    """Download and validate each selected checkpoint via read_checkpoint before evaluation."""
    bucket, region = _s3_settings()
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename in filenames:
        target = destination / filename
        uri = f"s3://{bucket}/checkpoints/{source_run_id}/{filename}"
        subprocess.run(
            ["aws", "s3", "cp", uri, str(target), "--region", region, "--only-show-errors"],
            check=True,
        )
        # Validate FORMAT_VERSION and payload schema immediately after download.
        read_checkpoint(target)
        paths.append(target)
    return paths


def _write_checksums(*, run_dir: Path, filenames: tuple[str, ...]) -> Path:
    lines = [f"{_sha256_file(run_dir / name)}  {name}" for name in filenames]
    path = run_dir / "SHA256SUMS"
    with NamedTemporaryFile(dir=run_dir, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _arm_flags(*, arm_name: str) -> dict:
    for name, flags in PROFILE_ARMS:
        if name == arm_name:
            return dict(flags)
    raise ValueError(f"Unknown profile arm: {arm_name!r}")


def _run_single_arm(
    *, arm_name: str, checkpoints: list[Path], config: dict, output_dir: Path) -> dict:
    """Execute one isolated P0/P1/P2 benchmark arm on CUDA and persist timing & trial summaries."""
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    flags = _arm_flags(arm_name=arm_name)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    outcome = evaluate_checkpoints(
        checkpoint_paths=checkpoints,
        config=config,
        output_dir=output_dir,
        device=torch.device("cuda"),
        run_id=arm_name,
        log_metrics=False,
        **flags,
    )
    wall_sec = perf_counter() - started
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    per_checkpoint = [
        {
            "filename": item["filename"],
            "step": item["step"],
            "duration_sec": item["duration_sec"],
            "success_rate": item["summary"]["overall"]["success_rate"],
            "successes": item["summary"]["overall"]["successes"],
            "trials": item["summary"]["overall"]["trials"],
        }
        for item in outcome["results"]["checkpoints"]
    ]
    arm_record = {
        "arm": arm_name,
        "flags": flags,
        "wall_sec": wall_sec,
        "mean_checkpoint_sec": sum(item["duration_sec"] for item in per_checkpoint) / len(per_checkpoint),
        "peak_vram_mib": peak_vram_mib,
        "checkpoints": per_checkpoint,
        "run_dir": outcome["run_dir"],
    }
    _atomic_write_json(path=output_dir / f"{arm_name}-summary.json", value=arm_record)
    return arm_record


def _compare_trials(*, reference_dir: Path, candidate_dir: Path) -> dict:
    """Count exact outcome differences (success, steps, exit_reason) across matched trials."""
    def load_trials(directory: Path) -> dict:
        records = {}
        for line in (directory / "trials.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["checkpoint_step"], row["task"], row["state_index"])
            records[key] = row
        return records

    ref = load_trials(reference_dir)
    cand = load_trials(candidate_dir)
    if set(ref) != set(cand):
        return {"matched_keys": False, "outcome_diffs": len(ref), "success_flips": len(ref)}
    outcome_diffs = 0
    success_flips = 0
    for key, ref_row in ref.items():
        cand_row = cand[key]
        if (cand_row["success"], cand_row["steps"], cand_row["exit_reason"]) != (
            ref_row["success"], ref_row["steps"], ref_row["exit_reason"]
        ):
            outcome_diffs += 1
        if cand_row["success"] != ref_row["success"]:
            success_flips += 1
    return {
        "matched_keys": True,
        "trials": len(ref),
        "outcome_diffs": outcome_diffs,
        "success_flips": success_flips,
    }


def _run_profile_suite(*, config_path: Path, run_dir: Path, checkpoints: list[Path]) -> dict:
    """Run every P0/P1/P2 arm in its own subprocess so workers and CUDA contexts start clean."""
    subset = evaluation_snapshots(
        snapshots=[(idx, path) for idx, path in enumerate(checkpoints)],
        num_evaluations=min(PROFILE_CHECKPOINT_COUNT, len(checkpoints)),
    )
    selected_paths = [path for _, path in subset]
    arm_list_path = run_dir / "arm-checkpoints.json"
    _atomic_write_json(path=arm_list_path, value=[str(path) for path in selected_paths])
    arms_dir = run_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    arm_records = []
    for arm_name, _ in PROFILE_ARMS:
        print(f"=== Running profile arm: {arm_name} ({len(selected_paths)} checkpoints) ===", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--config", str(config_path),
                "--source-run-id", "internal",
                "--arm", arm_name,
                "--arm-checkpoints", str(arm_list_path),
                "--arm-output", str(arms_dir),
            ],
            check=True,
        )
        record = json.loads((arms_dir / f"{arm_name}-summary.json").read_text(encoding="utf-8"))
        arm_records.append(record)

    baseline = next(item for item in arm_records if item["arm"] == "baseline")
    baseline_dir = Path(baseline["run_dir"])
    for record in arm_records:
        record["speedup_vs_baseline"] = round(baseline["wall_sec"] / record["wall_sec"], 3)
        record["vs_baseline"] = _compare_trials(
            reference_dir=baseline_dir,
            candidate_dir=Path(record["run_dir"]),
        )
    return {
        "mode": "profile_rollouts",
        "checkpoints_per_arm": [path.name for path in selected_paths],
        "arms": arm_records,
    }


def main(*, argv: list[str] | None = None) -> int:
    """Download selected S3 checkpoints and execute standard evaluation or P0/P1/P2 profiling."""
    args = parse_args(argv=argv)
    if args.arm is not None:
        if args.arm_checkpoints is None or args.arm_output is None:
            raise ValueError("--arm requires --arm-checkpoints and --arm-output")
        config = load_config(path=args.config)
        checkpoints = [Path(item) for item in json.loads(args.arm_checkpoints.read_text(encoding="utf-8"))]
        _run_single_arm(
            arm_name=args.arm,
            checkpoints=checkpoints,
            config=config,
            output_dir=args.arm_output)
        return 0

    _validate_run_id(run_id=args.source_run_id)
    config = load_config(path=args.config)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S-%f")
    run_name = f"eval-{args.source_run_id}-{timestamp}"
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Publish protocol.json immediately so backup discovery and handoff pass cleanly.
    protocol = {
        "mode": "rollout_eval",
        "run_name": run_name,
        "source_run_id": args.source_run_id,
        "checkpoint_step": args.checkpoint_step,
        "profile_rollouts": bool(args.profile_rollouts),
        "rollout_protocol": evaluation_protocol(config=config),
        "config_sha256": _sha256_file(args.config),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(path=run_dir / "protocol.json", value=protocol)

    all_snapshots = _list_s3_snapshots(
        source_run_id=args.source_run_id,
        checkpoint_step=args.checkpoint_step,
    )
    if args.checkpoint_step is not None:
        budgeted = all_snapshots
    else:
        # Use the same eligibility and num_evaluations budget as training auto-evaluation.
        budgeted = select_evaluation_snapshots(
            snapshots={step: (step, filename) for step, filename in all_snapshots},
            final_step=config["num_steps"],
            save_every_n_steps=config["checkpoint"]["save_every_n_steps"],
            num_evaluations=config["rollout"]["num_evaluations"],
        )
    filenames = [filename for _, filename in budgeted]
    print(f"Downloading {len(filenames)} checkpoints from {args.source_run_id}...", flush=True)
    local_checkpoints = _download_checkpoints(
        source_run_id=args.source_run_id,
        filenames=filenames,
        destination=run_dir / "downloaded_checkpoints",
    )

    if args.profile_rollouts:
        summary = _run_profile_suite(
            config_path=args.config,
            run_dir=run_dir,
            checkpoints=local_checkpoints,
        )
        _atomic_write_json(path=run_dir / "results.json", value=summary)
        _write_checksums(run_dir=run_dir, filenames=("protocol.json", "results.json"))
    else:
        if not torch.cuda.is_available():
            raise ValueError("CUDA is not available")
        outcome = evaluate_checkpoints(
            checkpoint_paths=local_checkpoints,
            config=config,
            output_dir=run_dir,
            device=torch.device("cuda"),
            run_id=run_name,
            log_metrics=bool(config.get("wandb", {}).get("enabled", False)),
            reuse_vlm=config["rollout"]["reuse_vlm"],
        )
        selection = select_checkpoint(results=outcome["results"])
        _atomic_write_json(
            path=run_dir / "results.json",
            value={
                "mode": "standard_eval",
                "source_run_id": args.source_run_id,
                "evaluation": outcome["results"],
                "selection": selection,
            },
        )
        _write_checksums(run_dir=run_dir, filenames=("protocol.json", "results.json"))

    print(f"Completed vast-eval run {run_name} in {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
