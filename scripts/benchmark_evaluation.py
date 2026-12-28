#!/usr/bin/env python3
"""Run the evaluation-only paired rollout study from pinned S3 checkpoints."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nano_pi0.benchmarking import evaluation, inputs, paired, paired_analysis

CONFIG = ROOT / "configs/benchmark-evaluation.yaml"
S3_ENV = ROOT / ".vast-train/s3-env.env"
ALLOWED_ENV_KEYS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "S3_BUCKET",
)


def parse_args(*, argv=None):
    """Accept the driver's byte-identical evaluation config snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args(argv)


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _load_s3_env(*, path=S3_ENV):
    """Load transferred AWS credentials and region without printing their values."""
    if not Path(path).is_file():
        return
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if not separator or key not in ALLOWED_ENV_KEYS:
            continue
        parts = shlex.split(value)
        if len(parts) == 1:
            os.environ.setdefault(key, parts[0])


def _download_checkpoint(*, checkpoint, run_id, directory, bucket, env):
    """Download one pinned checkpoint and reject any SHA-256 mismatch."""
    target = Path(directory) / checkpoint["filename"]
    if target.is_file() and inputs.file_sha256(path=target) == checkpoint["sha256"]:
        return target
    Path(directory).mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    uri = f"s3://{bucket}/checkpoints/{run_id}/{checkpoint['filename']}"
    try:
        subprocess.run(
            ["aws", "s3", "cp", uri, str(temporary), "--only-show-errors"],
            check=True,
            env=env,
        )
        if inputs.file_sha256(path=temporary) != checkpoint["sha256"]:
            raise ValueError(
                f"Downloaded checkpoint SHA-256 mismatch for {checkpoint['name']}"
            )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _download_checkpoints(*, config, directory, bucket):
    """Download every pinned checkpoint or reuse an already verified local copy."""
    env = dict(os.environ)
    env.setdefault("S3_BUCKET", bucket)
    entries = {}
    for checkpoint in config["checkpoints"]:
        entries[checkpoint["name"]] = _download_checkpoint(
            checkpoint=checkpoint,
            run_id=config["run_id"],
            directory=directory,
            bucket=bucket,
            env=env,
        )
    return entries


def _pin_and_verify(*, config, entries, directory):
    """Build and pin the manifest, then enforce compatibility with the frozen config."""
    for expected in config["checkpoints"]:
        path = entries.get(expected["name"])
        if path is None or not Path(path).is_file():
            raise ValueError(f"Missing checkpoint file for {expected['name']}")
        if inputs.file_sha256(path=path) != expected["sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {expected['name']}")
    manifest = inputs.build_manifest(
        entries=entries,
        run_id=config["run_id"],
        code_revision=_git_commit(),
    )
    by_name = {item["name"]: item for item in manifest["objects"]}
    for expected in config["checkpoints"]:
        item = by_name.get(expected["name"])
        if item is None:
            raise ValueError(f"Manifest missing checkpoint {expected['name']}")
        if item["filename"] != expected["filename"]:
            raise ValueError(f"Checkpoint filename mismatch for {expected['name']}")
        if item["global_step"] != expected["step"]:
            raise ValueError(f"Checkpoint step mismatch for {expected['name']}")
        if item["sha256"] != expected["sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {expected['name']}")
    records = [
        {
            "name": item["name"],
            **{key: value for key, value in item.items() if key not in ("name", "filename")},
        }
        for item in manifest["objects"]
    ]
    compatibility = inputs.compare_checkpoints(records=records)
    if not compatibility["compatible"]:
        raise ValueError(
            "Incompatible checkpoint inputs: "
            + ", ".join(compatibility["inconsistent_fields"])
        )
    reference = records[0]
    if reference["dataset"] != config["dataset"]:
        raise ValueError("Evaluation config dataset does not match checkpoint dataset")
    if reference["model_config"] != config["model"]:
        raise ValueError("Evaluation config model does not match checkpoint model")
    if reference["vlm_revision"] != config["vlm"]["revision"]:
        raise ValueError("Evaluation config VLM revision does not match checkpoint")
    rollout = reference["rollout"]
    for key in evaluation.ROLLOUT_KEYS:
        if rollout.get(key) != config["rollout"][key]:
            raise ValueError(f"Evaluation config rollout.{key} does not match checkpoint")
    manifest_path = Path(directory) / "manifest.json"
    paired.publish_json(path=manifest_path, data=manifest)
    protocol_entries = [
        {
            "name": item["name"],
            "path": str(entries[item["name"]]),
            "filename": item["filename"],
            "sha256": item["sha256"],
            "step": item["global_step"],
            "run_id": item["run_id"],
        }
        for item in manifest["objects"]
    ]
    return manifest, manifest_path, compatibility, protocol_entries


def _publish_report(*, output_dir, report, name):
    paired.publish_json(path=Path(output_dir) / name, data=report)


def execute(*, config, directory, output_root):
    """Download, verify, run, analyze and publish one evaluation-only study artifact."""
    directory = Path(directory)
    entries = _download_checkpoints(
        config=config,
        directory=directory,
        bucket=os.environ.get("S3_BUCKET", "nano-pi0"),
    )
    manifest, manifest_path, compatibility, checkpoints = _pin_and_verify(
        config=config,
        entries=entries,
        directory=directory,
    )
    protocol = paired.build_protocol(
        checkpoints=checkpoints,
        base_seeds=tuple(config["base_seeds"]),
        block_order_seed=config["block_order_seed"],
        tolerances=config["tolerances"],
    )
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    output_dir = Path(output_root) / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = evaluation.execution_provenance(manifest_path=manifest_path)
    metadata["source_run_id"] = config["run_id"]

    def record(label, payload):
        print(
            f"Evaluation: {label} {json.dumps(payload, allow_nan=False, sort_keys=True)}",
            flush=True,
        )

    results = paired.run_paired(
        protocol=protocol,
        directory=directory,
        output_dir=output_dir,
        record=record,
        warmup=True,
        metadata=metadata,
    )
    analysis = paired_analysis.analyze_results(results=results)
    analysis_path = output_dir / "analysis.json"
    paired.publish_json(path=analysis_path, data=analysis)
    report = {
        "mode": "evaluation",
        "run_name": run_name,
        "source_run_id": config["run_id"],
        "protocol_fingerprint": protocol["fingerprint"],
        "checkpoints": [
            {
                "name": item["name"],
                "filename": item["filename"],
                "step": item["global_step"],
                "sha256": item["sha256"],
            }
            for item in manifest["objects"]
        ],
        "compatibility": compatibility,
        "status": results["status"],
        "coverage": results["coverage"],
        "decision": analysis["decision"],
        "decision_recommendation": analysis["recommendation"],
        "gates": {
            name: gate["status"]
            for name, gate in analysis.get("gates", {}).items()
        },
        "results_sha256": inputs.file_sha256(path=output_dir / "results.json"),
        "analysis_sha256": inputs.file_sha256(path=analysis_path),
        "checksums_sha256": inputs.file_sha256(path=output_dir / "checksums.json"),
        "protocol_sha256": inputs.file_sha256(path=output_dir / "protocol.json"),
    }
    paired.publish_json(path=output_dir / "evaluation.json", data=report)
    if results["status"] != "complete":
        raise RuntimeError(
            f"Paired evaluation incomplete: {results['coverage']['issues']}"
        )
    return report


def main(*, argv=None):
    """Validate the frozen config, run the evaluation and publish its report."""
    args = parse_args(argv=argv)
    if args.config.read_bytes() != CONFIG.read_bytes():
        raise ValueError("Expected the pinned benchmark-evaluation config")
    config = evaluation.load_evaluation_config(path=args.config)
    _load_s3_env()
    directory = ROOT / ".vast-train/paired-inputs" / config["run_id"]
    output_root = ROOT / config["output_dir"]
    report = execute(config=config, directory=directory, output_root=output_root)
    print(json.dumps({
        "run_name": report["run_name"],
        "status": report["status"],
        "coverage_ok": report["coverage"]["ok"],
        "decision": report["decision"],
        "gates": report["gates"],
    }, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
