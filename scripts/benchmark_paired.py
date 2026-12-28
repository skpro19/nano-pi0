#!/usr/bin/env python3
"""Prepare and run the evaluation-only paired sequential versus batched study."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nano_pi0.benchmarking import inputs, paired


def parse_args(*, argv=None):
    """Parse the frozen paired-study inputs and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-run")
    parser.add_argument(
        "--base-seeds",
        nargs="+",
        type=int,
        default=list(paired.BASE_SEEDS),
    )
    parser.add_argument("--block-order-seed", type=int, default=paired.BLOCK_ORDER_SEED)
    parser.add_argument(
        "--protocol-only",
        action="store_true",
        help="write the frozen protocol and jobs without loading a model",
    )
    return parser.parse_args(argv)


def _source_sha256():
    """Fingerprint every evaluation source file so uncommitted edits are visible."""
    paths = sorted((ROOT / "nano_pi0").rglob("*.py"))
    paths.extend(
        ROOT / "scripts" / name
        for name in (
            "compare_rollouts.py",
            "benchmark_paired.py",
            "analyze_paired.py",
            "checkpoint_inputs.py",
        )
    )
    paths.append(ROOT / "configs" / "vast-train.yaml")
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            continue
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _environment(*, manifest):
    """Record host, code and GPU provenance without failing on unavailable tools."""
    record = {
        "started": time(),
        "manifest": str(manifest),
        "manifest_sha256": inputs.file_sha256(path=manifest),
        "source_sha256": _source_sha256(),
    }
    try:
        record["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
        record["gpu"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Cannot record required git/GPU execution provenance") from exc
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Cannot record required torch execution provenance") from exc
    record["torch"] = torch.__version__
    record["cuda"] = torch.version.cuda
    if not record["commit"] or not record["gpu"] or not record["cuda"]:
        raise RuntimeError("Execution provenance fields must be present and non-null")
    return record


def main(*, argv=None):
    """Freeze inputs, optionally prepare only the protocol, then run blocks."""
    args = parse_args(argv=argv)
    verification = inputs.verify_manifest(
        manifest_path=args.manifest,
        directory=args.directory,
        expected_run_id=args.expected_run,
    )
    inputs.require_compatible(verification=verification)
    entries = [
        {
            "name": item["name"],
            "path": item["path"],
            "filename": item["filename"],
            "sha256": item["sha256"],
            "step": item["global_step"],
            "run_id": item["run_id"],
        }
        for item in verification["objects"]
    ]
    protocol = paired.build_protocol(
        checkpoints=entries,
        base_seeds=tuple(args.base_seeds),
        block_order_seed=args.block_order_seed,
    )
    if args.protocol_only:
        path = paired.save_protocol(protocol=protocol, output_dir=args.output)
        print(json.dumps({
            "protocol": str(path),
            "fingerprint": protocol["fingerprint"],
            "blocks": len(protocol["blocks"]),
            "checkpoints": [item["name"] for item in protocol["checkpoints"]],
            "base_seeds": protocol["base_seeds"],
            "tolerances": protocol["tolerances"],
        }, allow_nan=False, sort_keys=True))
        return 0

    def record(label, payload):
        print(
            f"Paired: {label} {json.dumps(payload, allow_nan=False, sort_keys=True)}",
            flush=True,
        )

    results = paired.run_paired(
        protocol=protocol,
        directory=args.directory,
        output_dir=args.output,
        record=record,
        metadata=_environment(manifest=args.manifest),
    )
    print(json.dumps({
        "output": str(args.output),
        "protocol_fingerprint": protocol["fingerprint"],
        "status": results["status"],
        "coverage_ok": results["coverage"]["ok"],
        "blocks_complete": results["coverage"]["blocks_complete"],
        "blocks_expected": results["coverage"]["blocks_expected"],
        "pairs": results["coverage"]["pairs"],
    }, allow_nan=False, sort_keys=True))
    return 0 if results["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
