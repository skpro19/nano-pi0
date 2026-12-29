"""Load and validate the frozen end-to-end DataLoader benchmark manifest."""

import hashlib
from pathlib import Path
import random
import re

import yaml

from nano_pi0.training.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/benchmark-dataloader.yaml"
CONFIG_KEYS = (
    "kind",
    "workload",
    "workload_sha256",
    "schedule_seed",
    "steps_per_case",
    "worker_counts",
    "pin_memory_options",
    "persistent_worker_options",
    "output_dir",
    "tensorboard_log_dir",
)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _require_exact_keys(*, mapping, keys, scope):
    if not isinstance(mapping, dict):
        raise ValueError(f"{scope} must be a YAML mapping")
    missing = [key for key in keys if key not in mapping]
    unknown = [key for key in mapping if key not in keys]
    if missing or unknown:
        raise ValueError(f"{scope} keys must match (missing={missing}, unknown={unknown})")


def file_sha256(path: Path) -> str:
    """Hash a manifest or workload in bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative_path(*, value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path")
    if value.endswith(";") or any(char in value for char in "\x00\r\n"):
        raise ValueError(f"{label} contains an unsafe path character")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"{label} must be a safe project-relative path")
    if path.parts[0] == ".vast-train":
        raise ValueError(f"{label} must not live under .vast-train")
    return value


def _unique_options(*, values, label, kind):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a non-empty list")
    if any(type(value) is not kind for value in values):
        raise ValueError(f"{label} contains an invalid value")
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must not contain duplicates")
    return values


def is_dataloader_config(*, path):
    """Detect suite manifests without accepting arbitrary unknown schemas."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(raw, dict) and raw.get("kind") == "dataloader"


def scheduled_cases(
    *,
    worker_counts,
    pin_memory_options,
    persistent_worker_options,
    schedule_seed,
    seed):
    """Build every valid DataLoader triple in one deterministic shuffled order."""
    cases = []
    for workers in sorted(worker_counts):
        for pin_memory in sorted(pin_memory_options):
            for persistent_workers in sorted(persistent_worker_options):
                if workers == 0 and persistent_workers:
                    continue
                case_id = f"w{workers:02d}-pin{int(pin_memory)}-persist{int(persistent_workers)}"
                cases.append({
                    "id": case_id,
                    "num_workers": workers,
                    "pin_memory": pin_memory,
                    "persistent_workers": persistent_workers,
                    "seed": seed,
                })
    random.Random(schedule_seed).shuffle(cases)
    return cases


def load_dataloader_config(*, path=CONFIG_PATH):
    """Validate the suite manifest, bind its workload and derive the case schedule."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _require_exact_keys(mapping=raw, keys=CONFIG_KEYS, scope="dataloader config")
    if raw["kind"] != "dataloader":
        raise ValueError("dataloader config kind must be 'dataloader'")
    workload_rel = _safe_relative_path(value=raw["workload"], label="workload")
    workload_sha = raw["workload_sha256"]
    if not isinstance(workload_sha, str) or not SHA256_PATTERN.fullmatch(workload_sha):
        raise ValueError("workload_sha256 must be a full lowercase SHA-256")
    workload_path = ROOT / workload_rel
    if not workload_path.is_file():
        raise ValueError(f"Workload config is missing: {workload_rel}")
    if file_sha256(workload_path) != workload_sha:
        raise ValueError("Workload config SHA-256 does not match the manifest")
    workload = load_config(path=workload_path)
    if type(raw["schedule_seed"]) is not int:
        raise ValueError("schedule_seed must be an integer")
    steps = raw["steps_per_case"]
    if type(steps) is not int or steps < 1:
        raise ValueError("steps_per_case must be a positive integer")
    if steps != workload["num_steps"]:
        raise ValueError("steps_per_case must match the frozen workload num_steps")
    workers = _unique_options(
        values=raw["worker_counts"], label="worker_counts", kind=int)
    if any(value < 0 for value in workers):
        raise ValueError("worker_counts must be non-negative integers")
    pins = _unique_options(
        values=raw["pin_memory_options"], label="pin_memory_options", kind=bool)
    persistence = _unique_options(
        values=raw["persistent_worker_options"],
        label="persistent_worker_options",
        kind=bool,
    )
    output_dir = _safe_relative_path(value=raw["output_dir"], label="output_dir")
    tensorboard_dir = _safe_relative_path(
        value=raw["tensorboard_log_dir"], label="tensorboard_log_dir")
    cases = scheduled_cases(
        worker_counts=workers,
        pin_memory_options=pins,
        persistent_worker_options=persistence,
        schedule_seed=raw["schedule_seed"],
        seed=workload["seed"],
    )
    if not cases:
        raise ValueError("Dataloader schedule contains no cases")
    # Expose the same base fields callers use for dataset, model and VLM checks.
    config = dict(raw)
    config.update({
        "workload_config": workload,
        "workload_path": workload_rel,
        "dataset": workload["dataset"],
        "model": workload["model"],
        "vlm": workload["vlm"],
        "num_steps": steps,
        "cases": cases,
        "output_dir": output_dir,
        "tensorboard_log_dir": tensorboard_dir,
    })
    return config


def expected_case_ids(*, config):
    """Return case IDs in the exact executed order."""
    return [case["id"] for case in config["cases"]]


def find_case(*, config, case_id):
    """Require one exact scheduled case ID."""
    matches = [case for case in config["cases"] if case["id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown dataloader case: {case_id}")
    return matches[0]


def validate_completed_records(*, records, config):
    """Require exactly one complete record for every scheduled case."""
    expected = expected_case_ids(config=config)
    if not isinstance(records, list):
        raise ValueError("Dataloader cases must be a list")
    ids = [record.get("id") for record in records]
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError("Dataloader records do not match the scheduled case IDs")
    for record in records:
        if record.get("status") != "complete":
            raise ValueError(f"Dataloader case did not complete: {record.get('id')}")
    return {record["id"]: record for record in records}


def analyze_records(*, records, expected_cases, run_name):
    """Summarize one-pass end-to-end performance from persisted case records."""
    complete = [record for record in records if record.get("status") == "complete"]
    ranked = sorted(complete, key=lambda item: item["total_wall_s"])
    baseline_id = "w04-pin1-persist1"
    baseline = next((record for record in complete if record["id"] == baseline_id), None)
    rows = []
    for record in ranked:
        row = {
            "id": record["id"],
            "triple": record["triple"],
            "status": record["status"],
            "total_wall_s": record["total_wall_s"],
            "training_only_s": record["training_only_s"],
            "samples_per_s": record["samples_per_s"],
            "validation_s": record["validation_s"],
            "checkpoint_s": record["checkpoint_s"],
            "rollout_s": record["rollout_s"],
            "rollout_simulator_steps": record["rollout_simulator_steps"],
            "peak_host_memory_mib": record["peak_host_memory_mib"],
            "epochs_crossed": record["epochs_crossed"],
        }
        if baseline and record["id"] != baseline_id:
            row["training_throughput_gain_pct"] = round(
                100 * (record["samples_per_s"] / baseline["samples_per_s"] - 1), 3)
            row["total_wall_gain_pct"] = round(
                100 * (baseline["total_wall_s"] / record["total_wall_s"] - 1), 3)
        rows.append(row)
    failed = [record for record in records if record.get("status") != "complete"]
    return {
        "mode": "dataloader",
        "run_name": run_name,
        "expected_cases": expected_cases,
        "recorded_cases": len(records),
        "complete_cases": len(complete),
        "failed_cases": len(failed),
        "baseline_id": baseline_id,
        "ranking_metric": "total_wall_s excludes setup and includes checkpointing; no training-time scoring",
        "ranking": rows,
        "failures": [
            {"id": record.get("id"), "status": record.get("status"), "error": record.get("error")}
            for record in failed
        ],
    }
