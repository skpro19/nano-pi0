#!/usr/bin/env python3
"""Analyze paired rollout results and write a decision report."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nano_pi0.benchmarking import inputs, paired_analysis
from nano_pi0.benchmarking.paired import publish_json


def parse_args(*, argv=None):
    """Parse the paired results path and optional analysis output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--checksums", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def _verify_checksums(*, results_path, checksums_path, results_bytes):
    """Require results and recorded outputs to match the trusted checksum manifest."""
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    if checksums.get("algorithm") != "sha256":
        raise ValueError("Checksum manifest must use sha256")
    files = checksums.get("files", {})
    expected = files.get("results.json") or files.get(results_path.name)
    if expected is None:
        raise ValueError("Checksum manifest does not cover the results file")
    if hashlib.sha256(results_bytes).hexdigest() != expected:
        raise ValueError("results.json checksum mismatch")
    for relative, digest in files.items():
        path = checksums_path.parent / relative
        if not path.is_file():
            raise ValueError(f"Checksum manifest file is missing: {relative}")
        if inputs.file_sha256(path=path) != digest:
            raise ValueError(f"Checksum mismatch for {relative}")


def main(*, argv=None):
    """Compute the decision report and optionally save it atomically."""
    args = parse_args(argv=argv)
    checksums_path = args.checksums
    if checksums_path is None:
        checksums_path = args.results.parent / "checksums.json"
    if not checksums_path.is_file():
        raise ValueError(
            "A trusted checksums.json manifest is required before interpreting paired results"
        )
    results_bytes = args.results.read_bytes()
    _verify_checksums(
        results_path=args.results,
        checksums_path=checksums_path,
        results_bytes=results_bytes,
    )
    results = json.loads(results_bytes.decode("utf-8"))
    report = paired_analysis.analyze_results(results=results)
    if args.output is not None:
        publish_json(path=args.output, data=report)
    gates = report.get("gates", {})
    print(json.dumps({
        "decision": report["decision"],
        "gates": {name: gate["status"] for name, gate in gates.items()},
        "coverage": report.get("coverage"),
        "mean_bias_pp": report.get("mean_bias_pp"),
        "mean_bias_ci_pp": report.get("mean_bias_ci_pp"),
        "regret_pp": report.get("selection", {}).get("regret_pp"),
        "recommendation": report["recommendation"],
        "output": str(args.output) if args.output is not None else None,
    }, allow_nan=False, sort_keys=True))
    return 0 if report["decision"] != "incomplete_data" else 1


if __name__ == "__main__":
    raise SystemExit(main())
