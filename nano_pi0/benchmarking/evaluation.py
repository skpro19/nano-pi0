"""Validate and provision the evaluation-only paired rollout study."""

import hashlib
from pathlib import Path
import re
import subprocess

import yaml

from nano_pi0.benchmarking import inputs, paired
from nano_pi0.training.config import validate_policy_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/benchmark-evaluation.yaml"
CONFIG_KEYS = (
    "kind",
    "run_id",
    "checkpoints",
    "base_seeds",
    "block_order_seed",
    "tolerances",
    "output_dir",
    "dataset",
    "model",
    "vlm",
    "rollout",
)
CHECKPOINT_KEYS = ("name", "filename", "step", "sha256")
ROLLOUT_KEYS = ("trials_per_task", "max_env_steps", "execute_action_steps", "num_action_steps")
NAME_PATTERN = re.compile(r"[A-Za-z0-9._-]+")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _require_exact_keys(*, mapping, keys, scope):
    if not isinstance(mapping, dict):
        raise ValueError(f"{scope} must be a YAML mapping")
    missing = [key for key in keys if key not in mapping]
    unknown = [key for key in mapping if key not in keys]
    if missing or unknown:
        raise ValueError(
            f"{scope} keys must match (missing={missing}, unknown={unknown})"
        )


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


def is_evaluation_config(*, path):
    """Detect evaluation-only configs without accepting arbitrary unknown schemas."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(raw, dict) and raw.get("kind") == "evaluation"


def load_evaluation_config(*, path):
    """Validate the frozen evaluation config before any rental or model load."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    _require_exact_keys(mapping=raw, keys=CONFIG_KEYS, scope="evaluation config")
    if raw["kind"] != "evaluation":
        raise ValueError("evaluation config kind must be 'evaluation'")
    run_id = raw["run_id"]
    if not isinstance(run_id, str) or not NAME_PATTERN.fullmatch(run_id):
        raise ValueError("run_id must be a safe non-empty identifier")
    checkpoints = raw["checkpoints"]
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("checkpoints must be a non-empty list")
    names = set()
    filenames = set()
    for checkpoint in checkpoints:
        _require_exact_keys(
            mapping=checkpoint,
            keys=CHECKPOINT_KEYS,
            scope="evaluation checkpoint",
        )
        name = checkpoint["name"]
        filename = checkpoint["filename"]
        step = checkpoint["step"]
        sha256 = checkpoint["sha256"]
        if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
            raise ValueError("checkpoint name must be a safe identifier")
        if name in names:
            raise ValueError(f"duplicate checkpoint name: {name}")
        names.add(name)
        if (
            not isinstance(filename, str)
            or not NAME_PATTERN.fullmatch(filename)
            or Path(filename).name != filename
        ):
            raise ValueError("checkpoint filename must be a safe basename")
        if filename in filenames:
            raise ValueError(f"duplicate checkpoint filename: {filename}")
        filenames.add(filename)
        if type(step) is not int or step <= 0:
            raise ValueError("checkpoint step must be a positive integer")
        if not isinstance(sha256, str) or not SHA256_PATTERN.fullmatch(sha256):
            raise ValueError("checkpoint sha256 must be a full lowercase SHA-256")
    seeds = raw["base_seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int for seed in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ValueError("base_seeds must be unique integers")
    if type(raw["block_order_seed"]) is not int:
        raise ValueError("block_order_seed must be an integer")
    tolerances = paired._resolve_tolerances(tolerances=raw["tolerances"])
    output_dir = _safe_relative_path(
        value=raw["output_dir"],
        label="output_dir",
    )
    validate_policy_config(raw)
    revision = raw["vlm"]["revision"] if isinstance(raw["vlm"], dict) else None
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("vlm.revision must be a full lowercase 40-character commit SHA")
    rollout = raw["rollout"]
    _require_exact_keys(mapping=rollout, keys=ROLLOUT_KEYS, scope="rollout")
    for key in ROLLOUT_KEYS:
        if type(rollout[key]) is not int:
            raise ValueError(f"rollout.{key} must be an integer")
    if (
        rollout["trials_per_task"] != paired.TRIALS_PER_TASK
        or rollout["max_env_steps"] != paired.REQUIRED_MAX_ENV_STEPS
        or rollout["execute_action_steps"] != paired.REQUIRED_EXECUTE_ACTION_STEPS
        or rollout["num_action_steps"] != paired.REQUIRED_NUM_ACTION_STEPS
    ):
        raise ValueError("rollout settings must match the frozen paired study")
    config = dict(raw)
    config["tolerances"] = tolerances
    config["output_dir"] = output_dir
    return config


def source_sha256(*, root=ROOT):
    """Fingerprint every evaluation source file so uncommitted edits are visible."""
    root = Path(root)
    paths = sorted((root / "nano_pi0").rglob("*.py"))
    paths.extend(
        root / "scripts" / name
        for name in (
            "compare_rollouts.py",
            "benchmark_paired.py",
            "benchmark_evaluation.py",
            "analyze_paired.py",
            "checkpoint_inputs.py",
        )
    )
    paths.append(root / "configs/benchmark-evaluation.yaml")
    paths.append(root / "configs/vast-train.yaml")
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            continue
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def execution_provenance(*, manifest_path):
    """Require complete local execution provenance before any block is committed."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Cannot record required git/GPU execution provenance") from error
    import torch

    record = {
        "commit": commit,
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "manifest_sha256": inputs.file_sha256(path=manifest_path),
        "source_sha256": source_sha256(),
    }
    if not all(record[key] for key in ("commit", "gpu", "torch", "cuda")):
        raise RuntimeError("Execution provenance fields must be present and non-null")
    return record
