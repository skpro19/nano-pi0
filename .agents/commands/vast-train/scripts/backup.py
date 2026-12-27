#!/usr/bin/env python3
"""Discover one fresh run and sync/verify its checkpoints and TensorBoard logs."""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from workflow_common import BUCKET, CHECKPOINT_BASE, REGION, REPO, RUNS_BASE, atomic_write, digest


BENCHMARK_CONFIG = REPO / "configs/benchmark-rollouts.yaml"
FOLLOWUP_CONFIG = REPO / "configs/benchmark-followup.yaml"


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
    verify = subparsers.add_parser("verify")
    verify.add_argument("--run-name", required=True)
    verify.add_argument("--expected-step", type=int, required=True)
    verify.add_argument("--proof", required=True, help="Final proof JSON obtained over SSH")
    return parser.parse_args(argv)


def _config_roots(config_path: Path) -> tuple[Path, Path, Path]:
    config = yaml.safe_load(config_path.read_text())
    save_dir = Path(config["checkpoint"]["save_dir"])
    log_dir = Path(config["tensorboard"]["log_dir"])
    return REPO / save_dir, REPO / log_dir, config_path


def _has_files(path: Path) -> bool:
    return path.is_dir() and any(item.is_file() for item in path.rglob("*"))


def discover(*, config_path: Path) -> str:
    """Wait for both a saved checkpoint and TensorBoard output for exactly one run."""
    checkpoint_dir, log_dir, _ = _config_roots(config_path)
    names = set()
    for root in (checkpoint_dir, log_dir):
        if root.is_dir():
            names.update(path.name for path in root.iterdir() if path.is_dir())
    ready = sorted(name for name in names
                   if (checkpoint_dir / name).is_dir()
                   and any(path.is_file() for path in (checkpoint_dir / name).glob("*.pt"))
                   and _has_files(log_dir / name))
    if len(ready) > 1:
        raise RuntimeError(f"Expected one ready run directory, found {len(ready)}")
    if not ready:
        raise RuntimeError("Run is not ready: waiting for checkpoint and TensorBoard outputs")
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
    return {"run_name": run_name, "global_step": step, "sha256": digest(latest),
            "config_sha256": digest(config_path)}


def sync(*, config_path: Path, run_name: str, final_proof: Path | None = None) -> None:
    """Publish a proof only after all completed-run uploads succeed."""
    checkpoint_dir, log_dir, _ = _config_roots(config_path)
    bucket = _bucket()
    checkpoint_source = checkpoint_dir / run_name
    tensorboard_source = log_dir / run_name
    if not checkpoint_source.is_dir():
        raise RuntimeError(f"Missing checkpoint run directory: {checkpoint_source}")
    if not tensorboard_source.is_dir():
        raise RuntimeError(f"Missing TensorBoard run directory: {tensorboard_source}")
    destination = f"s3://{bucket}/{CHECKPOINT_BASE}/{run_name}/"
    tensorboard_destination = f"s3://{bucket}/{RUNS_BASE}/{run_name}/tensorboard/"
    excludes = ["--exclude", "*.tmp"]
    tensorboard_excludes = ["--exclude", "*.tmp"]
    if final_proof is not None:
        latest = checkpoint_source / "latest.pt"
        proof = _final_proof(latest=latest, config_path=config_path, run_name=run_name)
        # Force final copies because sync can skip same-sized replacements.
        for config, name in ((BENCHMARK_CONFIG, 'baseline'), (FOLLOWUP_CONFIG, 'followup')):
            if proof['config_sha256'] == digest(config):
                artifact = tensorboard_source / f'{name}.json'
                proof[f'{name}_sha256'] = digest(artifact)
                _aws('s3', 'cp', str(artifact), tensorboard_destination + artifact.name, '--only-show-errors')
                tensorboard_excludes.extend(['--exclude', artifact.name])
        _aws("s3", "cp", str(latest), destination + "latest.pt", "--only-show-errors")
        excludes.extend(["--exclude", "latest.pt"])
    _aws("s3", "sync", str(checkpoint_source), destination, *excludes, "--only-show-errors")
    _aws("s3", "sync", str(tensorboard_source), tensorboard_destination,
         *tensorboard_excludes, "--only-show-errors")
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


def _s3_digest(uri: str) -> str:
    """Hash binary stdout in bounded memory and reject even a late AWS failure."""
    region = os.environ.get("AWS_REGION", REGION)
    command = ["aws", "s3", "cp", uri, "-", "--only-show-errors", "--region", region]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        checksum = hashlib.file_digest(process.stdout, "sha256").hexdigest()
        if process.wait() != 0:
            raise RuntimeError(f"could not download {uri}")
    return checksum


def verify(*, run_name: str, expected_step: int, proof: dict) -> dict:
    """Bind streamed S3 bytes to the SSH proof and the local training target."""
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
    # The watcher exports its local config path from setup.env. Never let a
    # substituted config or omitted baseline hash downgrade a benchmark run.
    resolved_config = os.environ.get("RESOLVED_CONFIG")
    verify_baseline = "baseline_sha256" in proof or os.environ.get("CONFIG_SLUG") == "000-benchmark-rollouts"
    if BENCHMARK_CONFIG.is_file():
        verify_baseline |= proof.get("config_sha256") == digest(BENCHMARK_CONFIG)
    verify_followup = 'followup_sha256' in proof or os.environ.get('CONFIG_SLUG') == '000-benchmark-followup'
    if FOLLOWUP_CONFIG.is_file():
        verify_followup |= proof.get('config_sha256') == digest(FOLLOWUP_CONFIG)
    if (verify_baseline or verify_followup) and resolved_config and digest(Path(resolved_config)) != proof.get("config_sha256"):
        result["checkpoints"] = "failed: final proof does not match local config"
        return result
    if verify_baseline:
        objects.append((RUNS_BASE, "tensorboard/baseline.json", "baseline_sha256"))
    if verify_followup:
        objects.append((RUNS_BASE, 'tensorboard/followup.json', 'followup_sha256'))
    for base, name, key in objects:
        try:
            checksum = _s3_digest(f"s3://{bucket}/{base}/{run_name}/{name}")
        except (OSError, RuntimeError) as error:
            result["checkpoints"] = f"failed: {error}"
            return result
        if checksum != proof.get(key):
            result["checkpoints"] = f"failed: SHA-256 mismatch for {name}"
            return result
    result["checkpoints"] = f"verified latest.pt step {expected_step} and train-config.yaml SHA-256"
    if verify_baseline:
        result["checkpoints"] += " and baseline.json SHA-256"
    if verify_followup:
        result['checkpoints'] += ' and followup.json SHA-256'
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
            found = sorted(tags & {"train/loss", "step/loss", "rollout/overall/success_rate"})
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
        if args.command == "verify":
            result = verify(run_name=args.run_name, expected_step=args.expected_step,
                            proof=json.loads(args.proof))
            print(json.dumps(result))
            return 0 if result["checkpoints"].startswith("verified") and result["tensorboard"].startswith("verified") else 1
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, yaml.YAMLError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
