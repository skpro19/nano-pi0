#!/usr/bin/env python3
"""Pin or verify checkpoint inputs for the paired rollout study."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nano_pi0.benchmarking import inputs
from nano_pi0.benchmarking.paired import publish_json


def parse_args(*, argv=None):
    """Parse checkpoint pin and verification subcommands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pin = commands.add_parser("pin", help="hash and record checkpoint provenance")
    pin.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="named checkpoint file; repeat for each object",
    )
    pin.add_argument("--output", type=Path, required=True)
    pin.add_argument("--run-id")
    pin.add_argument("--commit")
    verify = commands.add_parser("verify", help="verify pins and compare compatibility")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--directory", type=Path, required=True)
    verify.add_argument("--expected-run")
    verify.add_argument("--report", type=Path)
    return parser.parse_args(argv)


def _entries(values):
    entries = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, received {value}")
        name, path = value.split("=", 1)
        if not name or not path:
            raise ValueError(f"Expected NAME=PATH, received {value}")
        if name in entries:
            raise ValueError(f"Duplicate checkpoint name: {name}")
        entries[name] = Path(path)
    return entries


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(*, argv=None):
    """Run the requested pin or verification command."""
    args = parse_args(argv=argv)
    if args.command == "pin":
        manifest = inputs.build_manifest(
            entries=_entries(args.checkpoint),
            run_id=args.run_id,
            code_revision=args.commit or _git_commit(),
        )
        publish_json(path=args.output, data=manifest)
        print(json.dumps({
            "manifest": str(args.output),
            "run_id": manifest["run_id"],
            "unique_experts": manifest["unique_experts"],
            "objects": [
                {
                    "name": item["name"],
                    "step": item["global_step"],
                    "sha256": item["sha256"],
                    "expert_fingerprint": item["expert_fingerprint"],
                    "success_rate": item["success_rate"],
                }
                for item in manifest["objects"]
            ],
            "notes": manifest["notes"],
        }, allow_nan=False, sort_keys=True))
        return 0

    verification = inputs.verify_manifest(
        manifest_path=args.manifest,
        directory=args.directory,
        expected_run_id=args.expected_run,
    )
    if args.report is not None:
        publish_json(path=args.report, data=verification)
    summary = {
        "run_id": verification["run_id"],
        "manifest": verification["manifest_path"],
        "compatible": verification["compatibility"]["compatible"],
        "inconsistent_fields": verification["compatibility"]["inconsistent_fields"],
        "provenance": verification["compatibility"]["provenance"],
        "notes": verification["compatibility"]["notes"],
    }
    print(json.dumps(summary, allow_nan=False, sort_keys=True))
    if not verification["compatibility"]["compatible"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
