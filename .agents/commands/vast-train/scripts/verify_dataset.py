#!/usr/bin/env python3
"""Verify transferred dataset files, manifest binding, and configured LIBERO schema."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.benchmarking import dataloader, evaluation
from nano_pi0.libero_states import verify_initial_states
from nano_pi0.training import config as config_module
from nano_pi0.training.data import build_dataset


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Read the uploaded config, manifest and dataset root paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args(argv)


def file_sha256(path: Path) -> str:
    """Hash a file in bounded blocks without loading it into memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify_transfer(*, config_path: Path, manifest_path: Path, dataset_root: Path) -> dict:
    """Bind the uploaded manifest to the selected config, then verify bytes and schema."""
    manifest = json.loads(manifest_path.read_text())
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("root"), str)
        or not isinstance(manifest.get("files"), dict)
    ):
        raise ValueError("Dataset manifest must contain a root string and files mapping")

    evaluation_only = evaluation.is_evaluation_config(path=config_path)
    if evaluation_only:
        config = evaluation.load_evaluation_config(path=config_path)
    elif dataloader.is_dataloader_config(path=config_path):
        config = dataloader.load_dataloader_config(path=config_path)["workload_config"]
    else:
        config = config_module.load_config(path=config_path)
    settings = config["dataset"]
    configured_root = Path(settings["root"])
    if Path(manifest["root"]) != configured_root:
        raise ValueError(
            f"Dataset manifest root {manifest['root']!r} does not match configured root {settings['root']!r}"
        )
    if dataset_root != configured_root:
        raise ValueError(
            f"Transferred dataset root {str(dataset_root)!r} does not match configured root {settings['root']!r}"
        )

    resolved_root = (
        configured_root
        if configured_root.is_absolute()
        else Path(config_module.PROJECT_ROOT) / configured_root
    )
    manifest_files = manifest["files"]

    # Every configured training task must be listed in the verified manifest.
    configured_files = config_module.dataset_paths(settings)
    configured_relative = {}
    for task, path in configured_files.items():
        try:
            relative = path.relative_to(resolved_root).as_posix()
        except ValueError as error:
            raise ValueError(f"Configured task {task!r} falls outside dataset root") from error
        if relative not in manifest_files:
            raise ValueError(f"Configured task {task!r} is absent from dataset manifest: {relative}")
        configured_relative[task] = relative

    for relative, expected in sorted(manifest_files.items()):
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Invalid dataset manifest path: {relative!r}")
        if (
            not isinstance(expected, dict)
            or type(expected.get("bytes")) is not int
            or expected["bytes"] < 0
            or not isinstance(expected.get("sha256"), str)
            or len(expected["sha256"]) != 64
        ):
            raise ValueError(f"Malformed dataset manifest entry: {relative!r}")
        path = resolved_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset file: {relative}")
        if path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Dataset size mismatch: {relative}")
        if file_sha256(path) != expected["sha256"]:
            raise ValueError(f"Dataset SHA-256 mismatch: {relative}")

    dataset = build_dataset(config)
    if len(dataset) == 0:
        raise ValueError("Dataset verification loaded zero samples")
    if len(dataset.cameras) != 2:
        raise ValueError(f"Expected 2 camera views, found {len(dataset.cameras)}")

    # Training rollouts use starts from the pinned checkout, not the S3 demo files.
    if not evaluation_only and config["rollout"]["enabled"]:
        verify_initial_states(
            task_files=configured_files,
            libero_checkout=PROJECT_ROOT / "third_party" / "LIBERO",
        )

    per_task = {task: 0 for task in configured_files}
    for task in dataset.task:
        per_task[task] += 1
    return {
        "files": len(manifest_files),
        "tasks": len(configured_relative),
        "action_chunk_size": config["model"]["action_chunk_size"],
        "samples": len(dataset),
        "per_task": per_task,
    }


def main(*, argv: list[str] | None = None) -> int:
    """Report a verified dataset only after every size and schema check passes."""
    args = parse_args(argv=argv)
    summary = verify_transfer(
        config_path=args.config,
        manifest_path=args.manifest,
        dataset_root=args.root,
    )
    print(
        f"Dataset verified: {summary['files']} files, {summary['tasks']} tasks, "
        f"{summary['samples']} samples, action_chunk_size={summary['action_chunk_size']}, "
        f"per_task={summary['per_task']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
