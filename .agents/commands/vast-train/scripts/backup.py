#!/usr/bin/env python3
"""Discover one fresh run and sync/verify its checkpoints and TensorBoard logs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

import yaml

from workflow_common import BUCKET, CHECKPOINT_BASE, REGION, REPO, RUNS_BASE, atomic_write, digest

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from nano_pi0.benchmarking import dataloader, paired_analysis
from auto_evaluation import evaluation_proof


BENCHMARK_CONFIG = REPO / "configs/benchmark-rollouts.yaml"
FOLLOWUP_CONFIG = REPO / "configs/benchmark-followup.yaml"
TB_DISABLED = "not_applicable: TensorBoard disabled"
SNAPSHOT_PARALLEL_THRESHOLD = 8
SNAPSHOT_MAX_WORKERS = 4


def _is_rollout_eval() -> bool:
    """Detect rollout-only Vast evaluation runs launched via /vast-eval."""
    return os.environ.get("BENCHMARK_MODE") == "rollout_eval"


def _evaluation_config(config_path: Path):
    """Detect evaluation-only configs without importing the torch-based framework."""
    raw = yaml.safe_load(Path(config_path).read_text())
    if isinstance(raw, dict) and raw.get("kind") == "evaluation":
        return raw
    return None


def _dataloader_config(config_path: Path):
    """Detect a DataLoader suite manifest without importing torch."""
    raw = yaml.safe_load(Path(config_path).read_text())
    if isinstance(raw, dict) and raw.get("kind") == "dataloader":
        return raw
    return None


def _dataloader_case_ids(config: dict) -> list[str]:
    """Derive the deterministic case IDs bound into a suite manifest."""
    cases = dataloader.scheduled_cases(
        worker_counts=config["worker_counts"],
        pin_memory_options=config["pin_memory_options"],
        persistent_worker_options=config["persistent_worker_options"],
        schedule_seed=config["schedule_seed"],
        seed=0,
    )
    return [case["id"] for case in cases]


def _dataloader_records(*, path: Path, config: dict) -> list[dict]:
    records = []
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataloader cases file: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    expected = _dataloader_case_ids(config)
    ids = [record.get("id") for record in records]
    if len(records) != len(expected) or set(ids) != set(expected):
        raise ValueError("Dataloader case records do not match the scheduled case IDs")
    if any(record.get("status") != "complete" for record in records):
        raise ValueError("Dataloader suite contains a non-complete case")
    return records


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Keep remote proof generation separate from local verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    discover = subparsers.add_parser("discover")
    discover.add_argument("--config", type=Path, required=True)
    sync = subparsers.add_parser("sync")
    sync.add_argument("--config", type=Path, required=True)
    sync.add_argument("--run-name", required=True)
    sync.add_argument("--final-proof", type=Path, help="Write proof for completed training only")
    prepare = subparsers.add_parser("prepare-evaluation")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--run-name", required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--run-name", required=True)
    verify.add_argument("--expected-step", type=int, required=True)
    verify.add_argument("--proof", required=True, help="Final proof JSON obtained over SSH")
    return parser.parse_args(argv)


def _config_roots(config: dict) -> tuple[Path, Path | None]:
    """Only explicit opt-out removes the training log directory requirement."""
    checkpoint_dir = REPO / config["checkpoint"]["save_dir"]
    tensorboard = config["tensorboard"]
    if tensorboard.get("enabled") is False:
        return checkpoint_dir, None
    return checkpoint_dir, REPO / tensorboard["log_dir"]


def _has_files(path: Path) -> bool:
    return path.is_dir() and any(item.is_file() for item in path.rglob("*"))


def discover(*, config_path: Path) -> str:
    """Wait for the artifact that marks exactly one ready run for its config mode."""
    if _is_rollout_eval():
        root = REPO / "outputs/vast-eval"
        ready = sorted(
            path.name for path in root.iterdir()
            if path.is_dir() and (path / "protocol.json").is_file()
        ) if root.is_dir() else []
        if len(ready) > 1:
            raise RuntimeError(f"Expected one ready vast-eval directory, found {len(ready)}")
        if not ready:
            raise RuntimeError("Rollout evaluation run is not ready: waiting for protocol artifact")
        return ready[0]
    config = _dataloader_config(config_path)
    if config is not None:
        root = REPO / config["output_dir"]
        ready = sorted(
            path.name for path in root.iterdir()
            if path.is_dir() and (path / "protocol.json").is_file()
        ) if root.is_dir() else []
        if len(ready) > 1:
            raise RuntimeError(f"Expected one ready dataloader directory, found {len(ready)}")
        if not ready:
            raise RuntimeError("Dataloader run is not ready: waiting for protocol artifact")
        return ready[0]
    config = _evaluation_config(config_path)
    if config is not None:
        root = REPO / config["output_dir"]
        ready = sorted(
            path.name for path in root.iterdir()
            if path.is_dir() and (path / "protocol.json").is_file()
        ) if root.is_dir() else []
        if len(ready) > 1:
            raise RuntimeError(f"Expected one ready evaluation directory, found {len(ready)}")
        if not ready:
            raise RuntimeError("Evaluation run is not ready: waiting for protocol artifact")
        return ready[0]
    checkpoint_dir, log_dir = _config_roots(yaml.safe_load(config_path.read_text()))
    ready = sorted(
        run.name for run in checkpoint_dir.iterdir()
        if run.is_dir() and any(path.is_file() for path in run.glob("*.pt"))
        and (log_dir is None or _has_files(log_dir / run.name))
    ) if checkpoint_dir.is_dir() else []
    if len(ready) > 1:
        raise RuntimeError(f"Expected one ready run directory, found {len(ready)}")
    if not ready:
        required = "checkpoint" if log_dir is None else "checkpoint and TensorBoard outputs"
        raise RuntimeError(f"Run is not ready: waiting for {required}")
    return ready[0]


def _aws(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    region = os.environ.get("AWS_REGION", REGION)
    return subprocess.run(["aws", *args, "--region", region],
                          capture_output=True, text=True, check=check)


def _bucket() -> str:
    return os.environ.get("S3_BUCKET", BUCKET)


def _final_proof(*, latest: Path, config_path: Path, run_name: str) -> dict:
    """Inspect only the trainer's own file on the instance, never an S3 download."""
    import torch

    expected = yaml.safe_load(config_path.read_text())["num_steps"]
    state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or state.get("run_id") != run_name:
        raise RuntimeError("latest.pt does not belong to the completed run")
    step = state.get("global_step")
    if type(step) is not int or step != expected or step <= 0:
        raise RuntimeError(f"latest.pt global_step={step!r}, expected {expected}")
    snapshots = [
        {"filename": path.name, "sha256": digest(path)}
        for path in sorted(latest.parent.glob("step_*.pt"))
        if path.is_file()
    ]
    return {"run_name": run_name, "global_step": step, "sha256": digest(latest),
            "config_sha256": digest(config_path), "snapshots": snapshots}


def _rollout_evaluation_enabled(config: dict) -> bool:
    """Detect regular training configs that produce post-training evaluation artifacts."""
    rollout = config.get("rollout")
    return isinstance(rollout, dict) and rollout.get("enabled") is True


def _evaluation_artifacts_source(*, run_name: str) -> Path:
    """Resolve the fixed auto-evaluation output directory for one training run."""
    return REPO / "outputs/evaluation" / run_name


def _sync_rollout_eval(*, config_path: Path, run_name: str, final_proof: Path | None) -> None:
    """Sync rollout-only evaluation results (excluding re-downloaded checkpoints) and write proof."""
    source = REPO / "outputs/vast-eval" / run_name
    if not source.is_dir():
        raise RuntimeError(f"Missing vast-eval run directory: {source}")
    required = ("protocol.json", "results.json", "SHA256SUMS")
    bucket = _bucket()
    destination = f"s3://{bucket}/{RUNS_BASE}/{run_name}/vast-eval/"
    proof = None
    if final_proof is not None:
        missing = [name for name in required if not (source / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Rollout evaluation final artifacts missing: {', '.join(missing)}")
        protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
        if protocol.get("run_name") != run_name:
            raise RuntimeError("Rollout evaluation protocol run_name does not match run")
        if protocol.get("config_sha256") != digest(config_path):
            raise RuntimeError("Rollout evaluation protocol config digest does not match snapshot")
        proof = {
            "mode": "rollout_eval",
            "run_name": run_name,
            "source_run_id": protocol.get("source_run_id"),
            "config_sha256": digest(config_path),
            "protocol_sha256": digest(source / "protocol.json"),
            "results_sha256": digest(source / "results.json"),
            "checksums_sha256": digest(source / "SHA256SUMS"),
        }
        for name in required:
            _aws("s3", "cp", str(source / name), destination + name, "--only-show-errors")
    _aws(
        "s3", "sync", str(source), destination,
        "--exclude", "*.tmp",
        "--exclude", "downloaded_checkpoints/*",
        "--only-show-errors",
    )
    _aws("s3", "cp", str(config_path),
         f"s3://{bucket}/{RUNS_BASE}/{run_name}/vast-eval-config.yaml", "--only-show-errors")
    control_dir = config_path.parent
    for name in ("training-log-tail.txt", "failure-resources.txt"):
        log_source = control_dir / "logs" / name
        if log_source.is_file():
            _aws("s3", "cp", str(log_source),
                 f"s3://{bucket}/{RUNS_BASE}/{run_name}/{name}", "--only-show-errors")
    if final_proof is not None:
        atomic_write(path=final_proof, text=json.dumps(proof) + "\n")


def _sync_dataloader(*, config_path: Path, run_name: str,
                     final_proof: Path | None) -> None:
    """Sync partial suite evidence and publish proof only after every case completes."""
    config = _dataloader_config(config_path)
    if config is None:
        raise RuntimeError("Expected a dataloader config")
    source = REPO / config["output_dir"] / run_name
    if not source.is_dir():
        raise RuntimeError(f"Missing dataloader run directory: {source}")
    bucket = _bucket()
    destination = f"s3://{bucket}/{RUNS_BASE}/{run_name}/dataloader/"
    proof = None
    if final_proof is not None:
        required = ("protocol.json", "cases.jsonl", "analysis.json", "report.html", "SHA256SUMS")
        missing = [name for name in required if not (source / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Dataloader final artifacts missing: {', '.join(missing)}")
        records = _dataloader_records(path=source / "cases.jsonl", config=config)
        protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
        if protocol.get("run_name") != run_name:
            raise RuntimeError("Dataloader protocol run_name does not match run")
        if protocol.get("steps_per_case") != config["steps_per_case"]:
            raise RuntimeError("Dataloader protocol steps do not match manifest")
        if protocol.get("config_sha256") != digest(config_path):
            raise RuntimeError("Dataloader protocol config digest does not match snapshot")
        proof = {
            "mode": "dataloader",
            "run_name": run_name,
            "config_sha256": digest(config_path),
            "case_steps": config["steps_per_case"],
            "expected_case_count": len(records),
            "case_ids": _dataloader_case_ids(config),
            "protocol_sha256": digest(source / "protocol.json"),
            "cases_sha256": digest(source / "cases.jsonl"),
            "analysis_sha256": digest(source / "analysis.json"),
            "report_sha256": digest(source / "report.html"),
            "checksums_sha256": digest(source / "SHA256SUMS"),
        }
        for name in required:
            _aws("s3", "cp", str(source / name), destination + name, "--only-show-errors")
    _aws("s3", "sync", str(source), destination, "--exclude", "*.tmp", "--only-show-errors")
    _aws("s3", "cp", str(config_path),
         f"s3://{bucket}/{RUNS_BASE}/{run_name}/dataloader-config.yaml", "--only-show-errors")
    control_dir = config_path.parent
    for name in ("training-log-tail.txt", "failure-resources.txt"):
        log_source = control_dir / "logs" / name
        if log_source.is_file():
            _aws("s3", "cp", str(log_source),
                 f"s3://{bucket}/{RUNS_BASE}/{run_name}/{name}", "--only-show-errors")
    if final_proof is not None:
        atomic_write(path=final_proof, text=json.dumps(proof) + "\n")


def _sync_evaluation(*, config_path: Path, run_name: str,
                     final_proof: Path | None) -> None:
    """Sync evaluation artifacts and publish proof only after key uploads succeed."""
    config = _evaluation_config(config_path)
    if config is None:
        raise RuntimeError("Expected an evaluation config")
    source = REPO / config["output_dir"] / run_name
    if not source.is_dir():
        raise RuntimeError(f"Missing evaluation run directory: {source}")
    required = ("evaluation.json", "results.json", "analysis.json", "checksums.json",
                "protocol.json")
    bucket = _bucket()
    destination = f"s3://{bucket}/{RUNS_BASE}/{run_name}/evaluation/"
    if final_proof is not None:
        missing = [name for name in required if not (source / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Evaluation final artifacts missing: {', '.join(missing)}"
            )
        proof = {
            "mode": "evaluation",
            "run_name": run_name,
            "source_run_id": config["run_id"],
            "config_sha256": digest(config_path),
            "evaluation_sha256": digest(source / "evaluation.json"),
            "results_sha256": digest(source / "results.json"),
            "analysis_sha256": digest(source / "analysis.json"),
            "checksums_sha256": digest(source / "checksums.json"),
            "protocol_sha256": digest(source / "protocol.json"),
        }
        for name in required:
            _aws("s3", "cp", str(source / name), destination + name, "--only-show-errors")
    _aws("s3", "sync", str(source), destination, "--exclude", "*.tmp", "--only-show-errors")
    _aws("s3", "cp", str(config_path),
         f"s3://{bucket}/{RUNS_BASE}/{run_name}/evaluation-config.yaml", "--only-show-errors")
    control_dir = config_path.parent
    for name in ("training-log-tail.txt", "failure-resources.txt"):
        log_source = control_dir / "logs" / name
        if log_source.is_file():
            _aws("s3", "cp", str(log_source),
                 f"s3://{bucket}/{RUNS_BASE}/{run_name}/{name}", "--only-show-errors")
    if final_proof is not None:
        atomic_write(path=final_proof, text=json.dumps(proof) + "\n")


def _wandb_transaction(run_name: str) -> Path:
    """Select only the native transaction file, never SDK logs or latest-run links."""
    pattern = re.compile(rf"(?:offline-)?run-[0-9]{{8}}_[0-9]{{6}}-{re.escape(run_name)}")
    matches = []
    for directory in (REPO / "outputs/wandb").glob("*"):
        if directory.is_symlink() or not pattern.fullmatch(directory.name):
            continue
        transaction = directory / f"run-{run_name}.wandb"
        if transaction.is_file() and not transaction.is_symlink():
            matches.append(transaction)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one W&B transaction file for {run_name}, found {len(matches)}")
    return matches[0]


def sync(*, config_path: Path, run_name: str, final_proof: Path | None = None) -> None:
    """Publish a proof only after all completed-run uploads succeed."""
    if _is_rollout_eval():
        _sync_rollout_eval(config_path=config_path, run_name=run_name, final_proof=final_proof)
        return
    if _dataloader_config(config_path) is not None:
        _sync_dataloader(config_path=config_path, run_name=run_name,
                         final_proof=final_proof)
        return
    if _evaluation_config(config_path) is not None:
        _sync_evaluation(config_path=config_path, run_name=run_name,
                         final_proof=final_proof)
        return
    config = yaml.safe_load(config_path.read_text())
    checkpoint_dir, log_dir = _config_roots(config)
    bucket = _bucket()
    checkpoint_source = checkpoint_dir / run_name
    tensorboard_source = log_dir / run_name if log_dir is not None else None
    if not checkpoint_source.is_dir():
        raise RuntimeError(f"Missing checkpoint run directory: {checkpoint_source}")
    if tensorboard_source is not None and not tensorboard_source.is_dir():
        raise RuntimeError(f"Missing TensorBoard run directory: {tensorboard_source}")
    destination = f"s3://{bucket}/{CHECKPOINT_BASE}/{run_name}/"
    tensorboard_destination = f"s3://{bucket}/{RUNS_BASE}/{run_name}/tensorboard/"
    excludes = ["--exclude", "*.tmp"]
    tensorboard_excludes = ["--exclude", "*.tmp"]
    evaluation = None
    if _rollout_evaluation_enabled(config):
        evaluation = _evaluation_artifacts_source(run_name=run_name)
    if final_proof is not None:
        latest = checkpoint_source / "latest.pt"
        proof = _final_proof(latest=latest, config_path=config_path, run_name=run_name)
        if evaluation is not None:
            proof["evaluation"] = evaluation_proof(source=evaluation, proof=proof, config=config)
        # Force final copies because sync can skip same-sized replacements.
        if config["wandb"]["enabled"]:
            transaction = _wandb_transaction(run_name)
            proof["wandb_sha256"] = digest(transaction)
            _aws("s3", "cp", str(transaction),
                 f"s3://{bucket}/{RUNS_BASE}/{run_name}/wandb/{transaction.name}", "--only-show-errors")
        for benchmark, name in ((BENCHMARK_CONFIG, 'baseline'), (FOLLOWUP_CONFIG, 'followup')):
            if proof['config_sha256'] == digest(benchmark):
                if tensorboard_source is None:
                    raise RuntimeError("Benchmark artifacts require TensorBoard output")
                artifact = tensorboard_source / f'{name}.json'
                proof[f'{name}_sha256'] = digest(artifact)
                _aws('s3', 'cp', str(artifact), tensorboard_destination + artifact.name, '--only-show-errors')
                tensorboard_excludes.extend(['--exclude', artifact.name])
        _aws("s3", "cp", str(latest), destination + "latest.pt", "--only-show-errors")
        excludes.extend(["--exclude", "latest.pt"])
    _aws("s3", "sync", str(checkpoint_source), destination, *excludes, "--only-show-errors")
    if tensorboard_source is not None:
        _aws("s3", "sync", str(tensorboard_source), tensorboard_destination,
             *tensorboard_excludes, "--only-show-errors")
    if evaluation is not None and (final_proof is not None or evaluation.is_dir()):
        # Force final copies in one transfer, including same-size report replacements.
        destination = f"s3://{bucket}/{RUNS_BASE}/{run_name}/evaluation/"
        if final_proof is None:
            _aws("s3", "sync", str(evaluation), destination, "--exclude", "*.tmp", "--only-show-errors")
        else:
            _aws("s3", "cp", str(evaluation), destination, "--recursive",
                 "--exclude", "*.tmp", "--only-show-errors")
    # A failed evaluation has no success proof, but the closed W&B history is still useful.
    if (evaluation is not None and final_proof is None and config["wandb"]["enabled"]
            and (config_path.parent / "state/failed").exists()
            and (config_path.parent / "state/training-backup-verified").exists()):
        transaction = _wandb_transaction(run_name)
        _aws("s3", "cp", str(transaction),
             f"s3://{bucket}/{RUNS_BASE}/{run_name}/wandb/{transaction.name}", "--only-show-errors")
    _aws("s3", "cp", str(config_path),
         f"s3://{bucket}/{RUNS_BASE}/{run_name}/train-config.yaml", "--only-show-errors")
    control_dir = config_path.parent
    for name in ("training-log-tail.txt", "failure-resources.txt"):
        source = control_dir / "logs" / name
        if source.is_file():
            _aws("s3", "cp", str(source),
                 f"s3://{bucket}/{RUNS_BASE}/{run_name}/{name}", "--only-show-errors")
    if final_proof is not None:
        atomic_write(path=final_proof, text=json.dumps(proof) + "\n")


def _s3_bytes(uri: str) -> bytes:
    """Read one bounded report object streamed from S3 for semantic verification."""
    region = os.environ.get("AWS_REGION", REGION)
    result = subprocess.run(
        ["aws", "s3", "cp", uri, "-", "--only-show-errors", "--region", region],
        capture_output=True,
        check=False,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(f"could not download {uri}")
    return result.stdout


def _s3_digest(uri: str) -> str:
    """Hash binary stdout in bounded memory and reject even a late AWS failure."""
    region = os.environ.get("AWS_REGION", REGION)
    command = ["aws", "s3", "cp", uri, "-", "--only-show-errors", "--region", region]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        checksum = hashlib.file_digest(process.stdout, "sha256").hexdigest()
        if process.wait() != 0:
            raise RuntimeError(f"could not download {uri}")
    return checksum


def _validated_snapshot_entries(*, snapshots) -> list[tuple[str, str]] | None:
    """Validate every snapshot name and digest before any S3 download starts."""
    if not isinstance(snapshots, list):
        return None
    entries = []
    seen = set()
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            return None
        name = snapshot.get("filename")
        expected = snapshot.get("sha256")
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not name.startswith("step_")
            or not name.endswith(".pt")
            or name in seen
            or not isinstance(expected, str)
            or len(expected) != 64
        ):
            return None
        seen.add(name)
        entries.append((name, expected))
    return entries


def _digest_s3_checks(
    *,
    checks: list[tuple[str, str]],
    parallel: bool) -> list[tuple[str, str, str | None, OSError | RuntimeError | None]]:
    """Hash URI/expected pairs in order, using at most four workers when parallel."""
    def digest_one(check: tuple[str, str]):
        uri, expected = check
        try:
            return uri, expected, _s3_digest(uri), None
        except (OSError, RuntimeError) as error:
            return uri, expected, None, error

    if not parallel:
        return [digest_one(check) for check in checks]
    with ThreadPoolExecutor(max_workers=SNAPSHOT_MAX_WORKERS) as executor:
        return list(executor.map(digest_one, checks))


def verify_training_snapshots(*, config_path: Path, run_name: str) -> dict:
    """Sync training artifacts, force latest.pt, and verify every local snapshot in S3."""
    config = yaml.safe_load(config_path.read_text())
    if _dataloader_config(config_path) is not None or _evaluation_config(config_path) is not None:
        raise RuntimeError("Expected a training config for snapshot verification")
    sync(config_path=config_path, run_name=run_name)
    checkpoint_dir, _ = _config_roots(config)
    latest = checkpoint_dir / run_name / "latest.pt"
    proof = _final_proof(latest=latest, config_path=config_path, run_name=run_name)
    snapshot_entries = _validated_snapshot_entries(snapshots=proof.get("snapshots"))
    if snapshot_entries is None:
        raise RuntimeError("malformed snapshot verification")
    bucket = _bucket()
    destination = f"s3://{bucket}/{CHECKPOINT_BASE}/{run_name}/"
    # Sync can skip same-sized replacements, so force the latest checkpoint copy.
    _aws("s3", "cp", str(latest), destination + "latest.pt", "--only-show-errors")
    base_checks = [
        (f"s3://{bucket}/{RUNS_BASE}/{run_name}/train-config.yaml", proof["config_sha256"]),
        (destination + "latest.pt", proof["sha256"]),
    ]
    snapshot_checks = [
        (destination + name, expected)
        for name, expected in snapshot_entries
    ]
    results = _digest_s3_checks(checks=base_checks, parallel=False)
    results.extend(_digest_s3_checks(
        checks=snapshot_checks,
        parallel=len(snapshot_checks) > SNAPSHOT_PARALLEL_THRESHOLD,
    ))
    for uri, expected, checksum, error in results:
        if error is not None:
            raise error
        if checksum != expected:
            raise RuntimeError(f"SHA-256 mismatch for {uri}")
    return proof


def _protocol_fingerprint(protocol: dict) -> str:
    payload = {key: value for key, value in protocol.items() if key != "fingerprint"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _trial_seed(*, base_seed, task, episode, repeat, stream):
    key = repr((base_seed, task, episode, repeat, stream))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


def _expected_protocol_blocks(config: dict) -> list[dict]:
    entries = [
        {
            "name": item["name"],
            "filename": item["filename"],
            "sha256": item["sha256"],
            "step": item["step"],
        }
        for item in config["checkpoints"]
    ]
    pairs = [(entry, seed) for entry in entries for seed in config["base_seeds"]]
    random.Random(config["block_order_seed"]).shuffle(pairs)
    blocks = []
    for index, (entry, seed) in enumerate(pairs):
        first = "sequential" if index % 2 == 0 else "batched"
        blocks.append({
            "block": index,
            "checkpoint": entry["name"],
            "checkpoint_filename": entry["filename"],
            "checkpoint_sha256": entry["sha256"],
            "checkpoint_step": entry["step"],
            "base_seed": seed,
            "order": [first, "batched" if first == "sequential" else "sequential"],
        })
    return blocks


def _trial_key(trial: dict) -> tuple:
    return tuple(trial.get(key) for key in (
        "task", "episode", "repeat", "env_seed", "policy_seed"
    ))


def _validate_protocol_jobs(*, block: dict, config: dict) -> str | None:
    jobs = block.get("jobs")
    if not isinstance(jobs, list) or len(jobs) != 40:
        return f"block {block.get('block')} must contain 40 jobs"
    keys = [_trial_key(job) for job in jobs if isinstance(job, dict)]
    if len(keys) != 40 or len(set(keys)) != 40:
        return f"block {block.get('block')} jobs must be unique full mappings"
    tasks = config["dataset"]["tasks"]
    base_seed = block.get("base_seed")
    for job in jobs:
        if set(job) != set(("task", "episode", "repeat", "env_seed", "policy_seed")):
            return f"block {block.get('block')} job keys invalid"
        if job["task"] not in tasks:
            return f"block {block.get('block')} job task invalid"
        expected_env = _trial_seed(
            base_seed=base_seed,
            task=job["task"],
            episode=job["episode"],
            repeat=0,
            stream="env",
        )
        expected_policy = _trial_seed(
            base_seed=base_seed,
            task=job["task"],
            episode=job["episode"],
            repeat=job["repeat"],
            stream="policy",
        )
        if job["env_seed"] != expected_env or job["policy_seed"] != expected_policy:
            return f"block {block.get('block')} job seeds do not match frozen derivation"
    for task in tasks:
        task_jobs = [job for job in jobs if job["task"] == task]
        if len(task_jobs) != 10:
            return f"block {block.get('block')} task {task} must have 10 trials"
        starts = {(job["task"], job["episode"]) for job in task_jobs}
        if len(starts) != 5:
            return f"block {block.get('block')} task {task} must have 5 starts"
        if any(job["repeat"] not in (0, 1) for job in task_jobs):
            return f"block {block.get('block')} task {task} repeat invalid"
        for task_key, episode in starts:
            repeats = sorted(
                job["repeat"] for job in task_jobs
                if job["task"] == task_key and job["episode"] == episode
            )
            if repeats != [0, 1]:
                return (
                    f"block {block.get('block')} task {task} start {episode} "
                    "must have repeats 0 and 1 once each"
                )
    return None


def _validate_raw_block(*, raw: dict, protocol_block: dict, config: dict) -> str | None:
    for field in (
        "block",
        "checkpoint",
        "checkpoint_sha256",
        "checkpoint_step",
        "base_seed",
        "order",
    ):
        if raw.get(field) != protocol_block.get(field):
            return f"block {protocol_block['block']} field {field} mismatch"
    if raw.get("complete") is not True:
        return f"block {protocol_block['block']} is not complete"
    cases = raw.get("cases", {})
    job_keys = {_trial_key(job) for job in protocol_block["jobs"]}
    arm_keys = {}
    for method in ("sequential", "batched"):
        case = cases.get(method)
        if not isinstance(case, dict):
            return f"block {protocol_block['block']} missing {method} case"
        expected_width = 1 if method == "sequential" else 16
        expected_batch = 1 if method == "sequential" else 16
        if (
            case.get("complete") is not True
            or case.get("status") != "complete"
            or case.get("method") != method
            or case.get("width") != expected_width
            or case.get("batch_size") != expected_batch
            or case.get("block") != protocol_block["block"]
            or case.get("checkpoint") != protocol_block["checkpoint"]
            or case.get("checkpoint_sha256") != protocol_block["checkpoint_sha256"]
            or case.get("base_seed") != protocol_block["base_seed"]
            or case.get("order") != protocol_block["order"]
        ):
            return f"block {protocol_block['block']} {method} case provenance invalid"
        trials = case.get("trials")
        if not isinstance(trials, list) or len(trials) != 40:
            return f"block {protocol_block['block']} {method} must have 40 trials"
        keys = []
        for trial in trials:
            if not isinstance(trial, dict) or type(trial.get("success")) is not bool:
                return f"block {protocol_block['block']} {method} trial success invalid"
            if (
                trial.get("method") != method
                or trial.get("block") != protocol_block["block"]
                or trial.get("checkpoint") != protocol_block["checkpoint"]
                or trial.get("checkpoint_sha256") != protocol_block["checkpoint_sha256"]
                or trial.get("base_seed") != protocol_block["base_seed"]
            ):
                return f"block {protocol_block['block']} {method} trial provenance invalid"
            keys.append(_trial_key(trial))
        if len(set(keys)) != 40 or set(keys) != job_keys:
            return f"block {protocol_block['block']} {method} trial identities mismatch"
        arm_keys[method] = set(keys)
    if arm_keys["sequential"] != arm_keys["batched"]:
        return f"block {protocol_block['block']} arms do not pair identical identities"
    return None


def _verify_dataloader(*, run_name: str, expected_step: int, proof: dict,
                       config: dict, config_path: Path) -> dict:
    """Verify complete suite records and uploaded final artifacts before cleanup."""
    bucket = _bucket()
    result = {
        "checkpoints": "failed",
        "tensorboard": "not_applicable: dataloader suite uses per-case TensorBoard",
        "dataloader": "failed",
    }
    if not isinstance(proof, dict) or proof.get("mode") != "dataloader":
        result["checkpoints"] = "failed: dataloader proof mode required"
        return result
    if proof.get("run_name") != run_name:
        result["checkpoints"] = "failed: wrong run in final proof"
        return result
    if expected_step != config.get("steps_per_case"):
        result["checkpoints"] = (
            f"failed: expected dataloader case steps {config.get('steps_per_case')}")
        return result
    if digest(config_path) != proof.get("config_sha256"):
        result["checkpoints"] = "failed: final proof does not match local config"
        return result
    expected_ids = _dataloader_case_ids(config)
    if (proof.get("case_steps") != config.get("steps_per_case")
            or proof.get("case_ids") != expected_ids
            or proof.get("expected_case_count") != len(expected_ids)):
        result["checkpoints"] = "failed: dataloader proof contract mismatch"
        return result
    objects = {
        "config": (f"{RUNS_BASE}/{run_name}/dataloader-config.yaml", "config_sha256"),
        "protocol": (f"{RUNS_BASE}/{run_name}/dataloader/protocol.json", "protocol_sha256"),
        "cases": (f"{RUNS_BASE}/{run_name}/dataloader/cases.jsonl", "cases_sha256"),
        "analysis": (f"{RUNS_BASE}/{run_name}/dataloader/analysis.json", "analysis_sha256"),
        "report": (f"{RUNS_BASE}/{run_name}/dataloader/report.html", "report_sha256"),
        "checksums": (f"{RUNS_BASE}/{run_name}/dataloader/SHA256SUMS", "checksums_sha256"),
    }
    payloads = {}
    digests = {}
    for key, (name, digest_key) in objects.items():
        try:
            data = _s3_bytes(f"s3://{bucket}/{name}")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            result["checkpoints"] = f"failed: {error}"
            return result
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != proof.get(digest_key):
            result["checkpoints"] = f"failed: SHA-256 mismatch for {name}"
            return result
        payloads[key] = data
        digests[key] = checksum
    try:
        protocol = json.loads(payloads["protocol"])
        records = [
            json.loads(line) for line in payloads["cases"].decode("utf-8").splitlines()
            if line.strip()
        ]
        analysis = json.loads(payloads["analysis"])
    except (UnicodeDecodeError, json.JSONDecodeError):
        result["checkpoints"] = "failed: malformed dataloader JSON artifact"
        return result
    if not all(isinstance(item, dict) for item in (protocol, analysis)):
        result["checkpoints"] = "failed: dataloader artifact is not a JSON object"
        return result
    if protocol.get("run_name") != run_name or protocol.get("config_sha256") != proof.get("config_sha256"):
        result["checkpoints"] = "failed: dataloader protocol provenance mismatch"
        return result
    ids = [record.get("id") for record in records]
    if (len(records) != len(expected_ids) or set(ids) != set(expected_ids)
            or any(record.get("status") != "complete" for record in records)):
        result["checkpoints"] = "failed: dataloader case records incomplete or mismatched"
        return result
    recomputed = dataloader.analyze_records(
        records=records,
        expected_cases=len(expected_ids),
        run_name=run_name,
    )
    if analysis != recomputed:
        result["checkpoints"] = "failed: dataloader analysis does not match case records"
        return result
    checksum_entries = {}
    for line in payloads["checksums"].decode("utf-8").splitlines():
        if not line.strip():
            continue
        checksum, separator, name = line.partition("  ")
        if not separator or len(checksum) != 64:
            result["checkpoints"] = "failed: malformed dataloader SHA256SUMS"
            return result
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            result["checkpoints"] = "failed: unsafe dataloader SHA256SUMS path"
            return result
        checksum_entries[name] = checksum
    for name in ("protocol.json", "cases.jsonl", "analysis.json", "report.html"):
        if checksum_entries.get(name) != digests[{
            "protocol.json": "protocol", "cases.jsonl": "cases",
            "analysis.json": "analysis", "report.html": "report",
        }[name]]:
            result["checkpoints"] = f"failed: dataloader checksum index mismatch for {name}"
            return result
    result["checkpoints"] = f"verified dataloader suite config and {len(records)} complete case records"
    result["dataloader"] = "verified complete cases, analysis, report and SHA256SUMS"
    return result


def _verify_rollout_eval(*, run_name: str, expected_step: int, proof: dict, config_path: Path | None) -> dict:
    """Verify uploaded /vast-eval protocol, results, and SHA256SUMS before releasing the instance."""
    bucket = _bucket()
    result = {
        "checkpoints": "failed",
        "tensorboard": "not_applicable: rollout-eval",
        "evaluation": "failed",
    }
    if not isinstance(proof, dict) or proof.get("mode") != "rollout_eval":
        result["checkpoints"] = "failed: rollout_eval proof mode required"
        return result
    if proof.get("run_name") != run_name:
        result["checkpoints"] = "failed: wrong run in final proof"
        return result
    if expected_step != 0:
        result["checkpoints"] = "failed: expected rollout-eval step target 0"
        return result
    if config_path is None or not config_path.is_file():
        result["checkpoints"] = "failed: trusted local config unavailable"
        return result
    if digest(config_path) != proof.get("config_sha256"):
        result["checkpoints"] = "failed: final proof does not match local config"
        return result
    expected_source = os.environ.get("EVAL_RUN_ID")
    if expected_source and proof.get("source_run_id") != expected_source:
        result["checkpoints"] = "failed: source run mismatch in final proof"
        return result
    objects = {
        "config": (f"{RUNS_BASE}/{run_name}/vast-eval-config.yaml", "config_sha256"),
        "protocol": (f"{RUNS_BASE}/{run_name}/vast-eval/protocol.json", "protocol_sha256"),
        "results": (f"{RUNS_BASE}/{run_name}/vast-eval/results.json", "results_sha256"),
        "checksums": (f"{RUNS_BASE}/{run_name}/vast-eval/SHA256SUMS", "checksums_sha256"),
    }
    payloads = {}
    digests = {}
    for key, (name, digest_key) in objects.items():
        try:
            data = _s3_bytes(f"s3://{bucket}/{name}")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            result["checkpoints"] = f"failed: {error}"
            return result
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != proof.get(digest_key):
            result["checkpoints"] = f"failed: SHA-256 mismatch for {name}"
            return result
        payloads[key] = data
        digests[key] = checksum
    try:
        protocol = json.loads(payloads["protocol"])
        results_doc = json.loads(payloads["results"])
    except (UnicodeDecodeError, json.JSONDecodeError):
        result["checkpoints"] = "failed: malformed rollout-eval JSON artifact"
        return result
    if not isinstance(protocol, dict) or not isinstance(results_doc, dict):
        result["checkpoints"] = "failed: rollout-eval artifact is not a JSON object"
        return result
    if protocol.get("run_name") != run_name or protocol.get("config_sha256") != proof.get("config_sha256"):
        result["checkpoints"] = "failed: rollout-eval protocol provenance mismatch"
        return result
    checksum_entries = {}
    for line in payloads["checksums"].decode("utf-8").splitlines():
        if not line.strip():
            continue
        checksum, separator, name = line.partition("  ")
        if not separator or len(checksum) != 64:
            result["checkpoints"] = "failed: malformed rollout-eval SHA256SUMS"
            return result
        checksum_entries[name] = checksum
    for name, key in (("protocol.json", "protocol"), ("results.json", "results")):
        if checksum_entries.get(name) != digests[key]:
            result["checkpoints"] = f"failed: rollout-eval checksum index mismatch for {name}"
            return result
    result["checkpoints"] = f"verified rollout-eval config and results for {proof.get('source_run_id')}"
    result["evaluation"] = "verified protocol, results and SHA256SUMS"
    return result


def _verify_evaluation(*, run_name: str, expected_step: int, proof: dict,
                       config: dict) -> dict:
    """Require complete, consistent evaluation reports before authorizing cleanup."""
    bucket = _bucket()
    result = {
        "checkpoints": "failed",
        "tensorboard": "not_applicable: evaluation-only",
        "evaluation": "failed",
    }
    if not isinstance(proof, dict) or proof.get("mode") != "evaluation":
        result["checkpoints"] = "failed: evaluation proof mode required"
        return result
    if proof.get("run_name") != run_name:
        result["checkpoints"] = "failed: wrong run in final proof"
        return result
    if expected_step != 0:
        result["checkpoints"] = "failed: expected evaluation step target 0"
        return result
    resolved_config = os.environ.get("RESOLVED_CONFIG")
    if not resolved_config or not Path(resolved_config).is_file():
        result["checkpoints"] = "failed: trusted local config unavailable"
        return result
    if digest(Path(resolved_config)) != proof.get("config_sha256"):
        result["checkpoints"] = "failed: final proof does not match local config"
        return result
    if proof.get("source_run_id") != config.get("run_id"):
        result["checkpoints"] = "failed: source run mismatch in final proof"
        return result

    objects = {
        "config": (f"{RUNS_BASE}/{run_name}/evaluation-config.yaml", "config_sha256"),
        "evaluation": (f"{RUNS_BASE}/{run_name}/evaluation/evaluation.json",
                       "evaluation_sha256"),
        "results": (f"{RUNS_BASE}/{run_name}/evaluation/results.json", "results_sha256"),
        "analysis": (f"{RUNS_BASE}/{run_name}/evaluation/analysis.json", "analysis_sha256"),
        "checksums": (f"{RUNS_BASE}/{run_name}/evaluation/checksums.json",
                      "checksums_sha256"),
        "protocol": (f"{RUNS_BASE}/{run_name}/evaluation/protocol.json",
                     "protocol_sha256"),
    }
    payloads = {}
    digests = {}
    for key, (name, digest_key) in objects.items():
        try:
            data = _s3_bytes(f"s3://{bucket}/{name}")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            result["checkpoints"] = f"failed: {error}"
            return result
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != proof.get(digest_key):
            result["checkpoints"] = f"failed: SHA-256 mismatch for {name}"
            return result
        payloads[key] = data
        digests[key] = checksum
    try:
        protocol = json.loads(payloads["protocol"])
        results = json.loads(payloads["results"])
        analysis = json.loads(payloads["analysis"])
        checksums = json.loads(payloads["checksums"])
        report = json.loads(payloads["evaluation"])
    except (UnicodeDecodeError, json.JSONDecodeError):
        result["checkpoints"] = "failed: malformed evaluation JSON artifact"
        return result
    if not all(isinstance(item, dict) for item in (
            protocol, results, analysis, checksums, report)):
        result["checkpoints"] = "failed: evaluation artifact is not a JSON object"
        return result
    fingerprint = _protocol_fingerprint(protocol)
    if protocol.get("fingerprint") != fingerprint:
        result["checkpoints"] = "failed: protocol fingerprint does not match contents"
        return result

    expected_checkpoints = config.get("checkpoints") or []
    expected_seeds = config.get("base_seeds") or []
    expected_blocks = len(expected_checkpoints) * len(expected_seeds)
    expected_block_specs = _expected_protocol_blocks(config=config)
    protocol_checkpoints = [
        {
            "name": item.get("name"),
            "filename": item.get("filename"),
            "step": item.get("step"),
            "sha256": item.get("sha256"),
            "run_id": item.get("run_id"),
        }
        for item in protocol.get("checkpoints", [])
    ]
    local_checkpoints = [
        {
            "name": item.get("name"),
            "filename": item.get("filename"),
            "step": item.get("step"),
            "sha256": item.get("sha256"),
            "run_id": config.get("run_id"),
        }
        for item in expected_checkpoints
    ]
    if protocol_checkpoints != local_checkpoints:
        result["checkpoints"] = "failed: protocol checkpoints do not match local config"
        return result
    frozen = (
        protocol.get("protocol_format") == 1
        and protocol.get("study") == "paired sequential versus batched rollout evaluation"
        and protocol.get("control") == {
            "method": "sequential", "width": 1, "batch_size": 1}
        and protocol.get("treatment") == {
            "method": "batched", "width": 16, "batch_size": 16}
        and protocol.get("base_seeds") == expected_seeds
        and protocol.get("block_order_seed") == config.get("block_order_seed")
        and protocol.get("tolerances") == config.get("tolerances")
        and protocol.get("trials_per_task") == 10
        and type(protocol.get("num_action_steps")) is int
        and protocol.get("num_action_steps") == 10
        and protocol.get("expected_trials") == 40
        and protocol.get("warmup_note") == (
            "one identical full-settings single-job warmup per method per checkpoint, "
            "outside timed trials"
        )
        and protocol.get("tie_rule") == (
            "highest score, then higher checkpoint global_step, then checkpoint name"
        )
    )
    if not frozen:
        result["checkpoints"] = "failed: protocol frozen settings mismatch"
        return result
    protocol_blocks = protocol.get("blocks", [])
    if not isinstance(protocol_blocks, list) or len(protocol_blocks) != expected_blocks:
        result["checkpoints"] = "failed: protocol block count mismatch"
        return result
    job_schedule = None
    for pblock, expected in zip(protocol_blocks, expected_block_specs):
        for field in expected:
            if pblock.get(field) != expected[field]:
                result["checkpoints"] = "failed: protocol block assignment mismatch"
                return result
        issue = _validate_protocol_jobs(block=pblock, config=config)
        if issue is not None:
            result["checkpoints"] = f"failed: {issue}"
            return result
        schedule = [
            (job["task"], job["episode"], job["repeat"])
            for job in pblock["jobs"]
        ]
        if job_schedule is None:
            job_schedule = schedule
        elif schedule != job_schedule:
            result["checkpoints"] = (
                "failed: protocol held-out episode schedule differs across blocks"
            )
            return result
    if (
        results.get("protocol_fingerprint") != fingerprint
        or results.get("protocol") != protocol
        or results.get("status") != "complete"
    ):
        result["checkpoints"] = "failed: results protocol or status invalid"
        return result
    coverage = results.get("coverage", {})
    if (
        coverage.get("ok") is not True
        or coverage.get("issues") != []
        or coverage.get("blocks_expected") != expected_blocks
        or coverage.get("blocks_complete") != expected_blocks
        or coverage.get("pairs") != expected_blocks * 40
    ):
        result["checkpoints"] = "failed: results coverage is incomplete"
        return result
    blocks = results.get("blocks", [])
    if not isinstance(blocks, list) or len(blocks) != expected_blocks or any(
        not isinstance(block, dict)
        or block.get("complete") is not True
        or block.get("protocol_fingerprint") != fingerprint
        for block in blocks
    ):
        result["checkpoints"] = "failed: results blocks are incomplete or inconsistent"
        return result

    required_files = {"results.json", "warmup.json"} | {
        f"blocks/block-{index:02d}.json" for index in range(expected_blocks)
    }
    if (
        checksums.get("algorithm") != "sha256"
        or not isinstance(checksums.get("files"), dict)
        or not required_files <= set(checksums["files"])
        or checksums["files"].get("results.json") != digests["results"]
    ):
        result["checkpoints"] = "failed: checksums manifest is incomplete"
        return result
    base_uri = f"s3://{bucket}/{RUNS_BASE}/{run_name}/evaluation/"
    fetched = {"results.json": payloads["results"]}
    for relative in sorted(required_files - {"results.json"}):
        try:
            data = _s3_bytes(base_uri + relative)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            result["checkpoints"] = f"failed: {error}"
            return result
        if hashlib.sha256(data).hexdigest() != checksums["files"][relative]:
            result["checkpoints"] = f"failed: SHA-256 mismatch for evaluation/{relative}"
            return result
        fetched[relative] = data
    for relative, expected in sorted(checksums["files"].items()):
        if relative in fetched:
            continue
        try:
            data = _s3_bytes(base_uri + relative)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            result["checkpoints"] = f"failed: {error}"
            return result
        if hashlib.sha256(data).hexdigest() != expected:
            result["checkpoints"] = f"failed: SHA-256 mismatch for evaluation/{relative}"
            return result
    raw_blocks = {}
    for index in range(expected_blocks):
        relative = f"blocks/block-{index:02d}.json"
        try:
            raw = json.loads(fetched[relative])
        except (UnicodeDecodeError, json.JSONDecodeError):
            result["checkpoints"] = f"failed: malformed {relative}"
            return result
        if not isinstance(raw, dict):
            result["checkpoints"] = f"failed: {relative} is not an object"
            return result
        issue = _validate_raw_block(
            raw=raw,
            protocol_block=protocol_blocks[index],
            config=config,
        )
        if issue is not None:
            result["checkpoints"] = f"failed: {issue}"
            return result
        raw_blocks[index] = raw
    results_blocks = {block.get("block"): block for block in blocks}
    if set(results_blocks) != set(range(expected_blocks)) or any(
        results_blocks[index] != raw_blocks[index] for index in range(expected_blocks)
    ):
        result["checkpoints"] = "failed: results blocks differ from checksummed raw blocks"
        return result
    try:
        warmup = json.loads(fetched["warmup.json"])
    except (UnicodeDecodeError, json.JSONDecodeError):
        result["checkpoints"] = "failed: malformed warmup.json"
        return result
    checkpoint_names = {item["name"] for item in expected_checkpoints}
    if (
        not isinstance(warmup, list)
        or not all(isinstance(item, dict) for item in warmup)
        or {item.get("checkpoint") for item in warmup} != checkpoint_names
        or any(
            not isinstance(item.get("sequential_s"), (int, float))
            or isinstance(item.get("sequential_s"), bool)
            or not isinstance(item.get("batched_s"), (int, float))
            or isinstance(item.get("batched_s"), bool)
            for item in warmup
        )
    ):
        result["checkpoints"] = "failed: warmup coverage invalid"
        return result
    allowed_decisions = {
        "within_tolerances",
        "ranking_useful_scores_biased",
        "unacceptable_bias_or_regret",
        "inconclusive",
    }
    if (
        report.get("mode") != "evaluation"
        or report.get("run_name") != run_name
        or report.get("source_run_id") != config.get("run_id")
        or report.get("status") != "complete"
        or report.get("protocol_fingerprint") != fingerprint
        or report.get("decision") not in allowed_decisions
        or report.get("coverage", {}).get("ok") is not True
    ):
        result["checkpoints"] = "failed: evaluation report content invalid"
        return result
    if (
        report.get("results_sha256") != digests["results"]
        or report.get("analysis_sha256") != digests["analysis"]
        or report.get("checksums_sha256") != digests["checksums"]
        or report.get("protocol_sha256") != digests["protocol"]
    ):
        result["checkpoints"] = "failed: evaluation report cross-artifact hash mismatch"
        return result
    report_checkpoints = [
        {
            "name": item.get("name"),
            "filename": item.get("filename"),
            "step": item.get("step"),
            "sha256": item.get("sha256"),
        }
        for item in report.get("checkpoints", [])
    ]
    local_report_checkpoints = [
        {
            "name": item.get("name"),
            "filename": item.get("filename"),
            "step": item.get("step"),
            "sha256": item.get("sha256"),
        }
        for item in expected_checkpoints
    ]
    if report_checkpoints != local_report_checkpoints:
        result["checkpoints"] = "failed: evaluation report checkpoints mismatch"
        return result
    if analysis.get("tolerances") != config.get("tolerances"):
        result["checkpoints"] = "failed: analysis tolerances mismatch"
        return result
    analysis_gates = analysis.get("gates", {})
    report_gates = report.get("gates", {})
    mandatory_gates = {
        "coverage", "mean_bias", "checkpoint_bias", "selection_regret", "ranking"
    }
    if (
        not isinstance(analysis_gates, dict)
        or not isinstance(report_gates, dict)
        or set(analysis_gates) != mandatory_gates
        or set(report_gates) != mandatory_gates
        or any(
            not isinstance(analysis_gates[name], dict)
            or analysis_gates[name].get("status") != report_gates[name]
            for name in mandatory_gates
        )
        or analysis_gates["coverage"].get("status") != "pass"
    ):
        result["checkpoints"] = "failed: analysis gates disagree with evaluation report"
        return result
    try:
        recomputed = paired_analysis.analyze_results(results=results)
    except (KeyError, TypeError, ValueError):
        result["checkpoints"] = "failed: analysis could not be recomputed from results"
        return result
    recomputed_gates = {
        name: gate["status"] for name, gate in recomputed.get("gates", {}).items()
    }
    recomputed_ranking = recomputed.get("ranking", {})
    analysis_ranking = analysis.get("ranking")
    if (
        set(recomputed_gates) != mandatory_gates
        or set(analysis_gates) != mandatory_gates
        or set(report_gates) != mandatory_gates
        or any(
            analysis_gates[name].get("status") != recomputed_gates[name]
            or report_gates[name] != recomputed_gates[name]
            for name in mandatory_gates
        )
        or recomputed.get("decision") not in allowed_decisions
        or analysis.get("decision") != recomputed["decision"]
        or report.get("decision") != recomputed["decision"]
        or analysis.get("protocol_fingerprint") != fingerprint
        or analysis.get("coverage", {}).get("ok") is not True
        or recomputed.get("coverage", {}).get("ok") is not True
        or not isinstance(analysis_ranking, dict)
        or analysis_ranking.get("agreement") != recomputed_ranking.get("agreement")
        or analysis_ranking.get("applicable") != recomputed_ranking.get("applicable")
        or not isinstance(recomputed_ranking.get("agreement"), bool)
    ):
        result["checkpoints"] = "failed: analysis gates do not match recomputed results"
        return result
    tau_analysis = analysis_ranking.get("tau_b")
    tau_recomputed = recomputed_ranking.get("tau_b")
    if (tau_analysis is None) != (tau_recomputed is None) or (
        tau_analysis is not None
        and not math.isclose(
            float(tau_analysis), float(tau_recomputed), rel_tol=0.0, abs_tol=1e-9
        )
    ):
        result["checkpoints"] = "failed: ranking tau-b does not match recomputed results"
        return result
    mean_analysis = analysis.get("mean_bias_pp")
    mean_recomputed = recomputed.get("mean_bias_pp")
    regret_analysis = (analysis.get("selection") or {}).get("regret_pp")
    regret_recomputed = (recomputed.get("selection") or {}).get("regret_pp")
    if (
        not math.isclose(
            float(mean_analysis), float(mean_recomputed), rel_tol=0.0, abs_tol=1e-9
        )
        or not math.isclose(
            float(regret_analysis), float(regret_recomputed), rel_tol=0.0, abs_tol=1e-9
        )
    ):
        result["checkpoints"] = "failed: analysis summary does not match recomputed results"
        return result
    result["checkpoints"] = "verified evaluation config and report artifacts"
    result["evaluation"] = (
        "verified complete paired results, analysis, protocol and checksums"
    )
    return result


def verify(*, run_name: str, expected_step: int, proof: dict) -> dict:
    """Bind streamed S3 bytes to the SSH proof and the local training target."""
    resolved_config = os.environ.get("RESOLVED_CONFIG")
    local_evaluation = None
    local_dataloader = None
    local_config_path = None
    if resolved_config:
        path = Path(resolved_config)
        if path.is_file():
            local_config_path = path
            local_evaluation = _evaluation_config(path)
            local_dataloader = _dataloader_config(path)
    proof_dataloader = isinstance(proof, dict) and proof.get("mode") == "dataloader"
    if local_dataloader is not None or proof_dataloader:
        if local_dataloader is None or local_config_path is None:
            return {
                "checkpoints": "failed: dataloader proof rejected for training config",
                "tensorboard": "not_applicable: dataloader suite",
                "dataloader": "failed",
            }
        if not proof_dataloader:
            return {
                "checkpoints": "failed: dataloader proof mode required for dataloader config",
                "tensorboard": "not_applicable: dataloader suite",
                "dataloader": "failed",
            }
        return _verify_dataloader(
            run_name=run_name,
            expected_step=expected_step,
            proof=proof,
            config=local_dataloader,
            config_path=local_config_path,
        )
    proof_rollout_eval = isinstance(proof, dict) and proof.get("mode") == "rollout_eval"
    if _is_rollout_eval() or proof_rollout_eval:
        if not _is_rollout_eval():
            return {
                "checkpoints": "failed: rollout_eval proof rejected for non-rollout-eval run",
                "tensorboard": "not_applicable: rollout-eval",
                "evaluation": "failed",
            }
        if not proof_rollout_eval:
            return {
                "checkpoints": "failed: rollout_eval proof mode required",
                "tensorboard": "not_applicable: rollout-eval",
                "evaluation": "failed",
            }
        return _verify_rollout_eval(
            run_name=run_name,
            expected_step=expected_step,
            proof=proof,
            config_path=local_config_path,
        )
    proof_evaluation = isinstance(proof, dict) and proof.get("mode") == "evaluation"
    if local_evaluation is not None or proof_evaluation:
        if local_evaluation is None:
            return {
                "checkpoints": "failed: evaluation proof rejected for training config",
                "tensorboard": "not_applicable: evaluation-only",
                "evaluation": "failed",
            }
        if not proof_evaluation:
            return {
                "checkpoints": "failed: evaluation proof mode required for evaluation config",
                "tensorboard": "not_applicable: evaluation-only",
                "evaluation": "failed",
            }
        return _verify_evaluation(
            run_name=run_name,
            expected_step=expected_step,
            proof=proof,
            config=local_evaluation,
        )
    bucket = _bucket()
    result = {"checkpoints": "failed", "tensorboard": "failed"}
    if not isinstance(proof, dict) or proof.get("run_name") != run_name:
        result["checkpoints"] = "failed: wrong run in final proof"
        return result
    if (expected_step <= 0 or type(proof.get("global_step")) is not int
            or proof["global_step"] != expected_step):
        result["checkpoints"] = f"failed: expected final step {expected_step}"
        return result
    objects = [(RUNS_BASE, "train-config.yaml", "config_sha256"),
               (CHECKPOINT_BASE, "latest.pt", "sha256")]
    # Bind the proof to the watcher's trusted snapshot before applying its log policy.
    disabled = False
    verify_wandb = "wandb_sha256" in proof
    config = None
    if resolved_config:
        snapshot = Path(resolved_config).read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != proof.get("config_sha256"):
            result["checkpoints"] = "failed: final proof does not match local config"
            return result
        config = yaml.safe_load(snapshot)
        disabled = config["tensorboard"].get("enabled") is False
        verify_wandb |= config["wandb"]["enabled"]
    evaluation_required = config is not None and _rollout_evaluation_enabled(config)
    has_evaluation_proof = "evaluation" in proof
    if evaluation_required or has_evaluation_proof:
        result["evaluation"] = "failed"
    if evaluation_required and not has_evaluation_proof:
        result["checkpoints"] = "failed: final proof is missing evaluation verification"
        return result
    if has_evaluation_proof and not evaluation_required:
        result["checkpoints"] = (
            "failed: trusted local config unavailable for evaluation proof"
            if config is None
            else "failed: evaluation proof rejected for training config"
        )
        return result
    if verify_wandb:
        objects.append((RUNS_BASE, f"wandb/run-{run_name}.wandb", "wandb_sha256"))
    # Never let an omitted baseline or followup hash downgrade a benchmark run.
    verify_baseline = "baseline_sha256" in proof or os.environ.get("CONFIG_SLUG") == "000-benchmark-rollouts"
    if BENCHMARK_CONFIG.is_file():
        verify_baseline |= proof.get("config_sha256") == digest(BENCHMARK_CONFIG)
    verify_followup = 'followup_sha256' in proof or os.environ.get('CONFIG_SLUG') == '000-benchmark-followup'
    if FOLLOWUP_CONFIG.is_file():
        verify_followup |= proof.get('config_sha256') == digest(FOLLOWUP_CONFIG)
    if verify_baseline:
        objects.append((RUNS_BASE, "tensorboard/baseline.json", "baseline_sha256"))
    if verify_followup:
        objects.append((RUNS_BASE, 'tensorboard/followup.json', 'followup_sha256'))
    snapshots = proof.get("snapshots")
    if not isinstance(snapshots, list):
        result["checkpoints"] = "failed: final proof is missing snapshot verifications"
        return result
    snapshot_entries = _validated_snapshot_entries(snapshots=snapshots)
    if snapshot_entries is None:
        result["checkpoints"] = "failed: malformed snapshot verification"
        return result
    for base, name, key in objects:
        try:
            checksum = _s3_digest(f"s3://{bucket}/{base}/{run_name}/{name}")
        except (OSError, RuntimeError) as error:
            result["checkpoints"] = f"failed: {error}"
            return result
        if checksum != proof.get(key):
            result["checkpoints"] = f"failed: SHA-256 mismatch for {name}"
            return result
    snapshot_results = _digest_s3_checks(
        checks=[
            (f"s3://{bucket}/{CHECKPOINT_BASE}/{run_name}/{name}", expected)
            for name, expected in snapshot_entries
        ],
        parallel=len(snapshot_entries) > SNAPSHOT_PARALLEL_THRESHOLD,
    )
    for (name, _), (_, expected, checksum, error) in zip(snapshot_entries, snapshot_results):
        if error is not None:
            result["checkpoints"] = f"failed: {error}"
            return result
        if checksum != expected:
            result["checkpoints"] = f"failed: SHA-256 mismatch for snapshot {name}"
            return result
    if evaluation_required:
        try:
            # A fresh directory makes missing S3 objects observable without per-file calls.
            with tempfile.TemporaryDirectory() as directory:
                _aws("s3", "sync", f"s3://{bucket}/{RUNS_BASE}/{run_name}/evaluation/",
                     directory, "--only-show-errors")
                evaluation_proof(source=Path(directory), proof=proof, config=config)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            result["checkpoints"] = f"failed: {error}"
            result["evaluation"] = f"failed: {error}"
            return result
        result["evaluation"] = (
            "verified evaluation artifacts, selected best, results and trials"
        )
    result["checkpoints"] = f"verified latest.pt step {expected_step} and train-config.yaml SHA-256"
    if snapshots:
        result["checkpoints"] += f" and {len(snapshots)} periodic snapshot SHA-256"
    if evaluation_required:
        result["checkpoints"] += " and evaluation artifact SHA-256"
    if verify_baseline:
        result["checkpoints"] += " and baseline.json SHA-256"
    if verify_followup:
        result['checkpoints'] += ' and followup.json SHA-256'
    if verify_wandb:
        result["checkpoints"] += " and W&B transaction SHA-256"
    if disabled and not (verify_baseline or verify_followup):
        result["tensorboard"] = TB_DISABLED
        return result
    with tempfile.TemporaryDirectory(prefix="nano-pi0-verify-") as directory:
        copied = _aws("s3", "cp", "--recursive", "--only-show-errors",
                      "--exclude", "*", "--include", "*tfevents*",
                      f"s3://{bucket}/{RUNS_BASE}/{run_name}/tensorboard/", directory, check=False)
        if copied.returncode != 0:
            result["tensorboard"] = "failed: could not download event files"
            return result
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            tags = set()
            for path in glob.glob(os.path.join(directory, "**", "*tfevents*"), recursive=True):
                accumulator = EventAccumulator(path, size_guidance={"scalars": 0})
                accumulator.Reload()
                tags.update(accumulator.Tags().get("scalars", []))
            found = sorted(tags & {"train/loss", "step/loss", "train/grad_norm", "perf/train_steps_per_sec"})
            if found:
                result["tensorboard"] = "verified: " + ", ".join(found)
            else:
                result["tensorboard"] = "failed: no training scalars found"
        except (OSError, ValueError, ImportError) as error:
            result["tensorboard"] = f"failed: {type(error).__name__}"
    return result


def main(*, argv: list[str] | None = None) -> int:
    """Exit successfully only when all requested checks pass."""
    args = parse_args(argv=argv)
    try:
        if args.command == "discover":
            print(discover(config_path=args.config))
            return 0
        if args.command == "sync":
            sync(config_path=args.config, run_name=args.run_name, final_proof=args.final_proof)
            return 0
        if args.command == "prepare-evaluation":
            proof = verify_training_snapshots(
                config_path=args.config, run_name=args.run_name)
            print(json.dumps(proof))
            return 0
        if args.command == "verify":
            result = verify(run_name=args.run_name, expected_step=args.expected_step,
                            proof=json.loads(args.proof))
            print(json.dumps(result))
            dedicated = result["tensorboard"].startswith("not_applicable")
            artifacts_verified = (
                result["tensorboard"].startswith("verified")
                or result["tensorboard"] == TB_DISABLED
                or (dedicated and result.get("evaluation", "").startswith("verified"))
                or (dedicated and result.get("dataloader", "").startswith("verified"))
            )
            return 0 if result["checkpoints"].startswith("verified") and artifacts_verified else 1
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, yaml.YAMLError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
