#!/usr/bin/env python3
"""Validate a staged frozen-VLM feature cache against the current training config."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.training.config import CONFIG_PATH, feature_cache_path, load_config
from nano_pi0.training.data import build_dataset, dataset_digest
from nano_pi0.training.features import FeatureCache


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the training config whose feature cache should be verified."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG_PATH)
    return parser.parse_args(argv)


def main(*, argv: list[str] | None = None):
    """Checksum-verify shards and bind the manifest to dataset and VLM identity."""
    args = parse_args(argv=argv)
    config = load_config(path=args.config)
    cache_dir = feature_cache_path(config["vlm_feature_cache"])
    dataset = build_dataset(config)
    cache = FeatureCache.load(
        directory=cache_dir,
        expected_dataset_digest=dataset_digest(dataset=dataset),
    )
    manifest_model = cache.manifest["model"]
    if manifest_model["vlm_revision"] != config["vlm"]["revision"]:
        raise ValueError(
            "Feature cache VLM revision does not match configured vlm.revision"
        )
    model_identity = {
        "vlm_id": manifest_model["vlm_id"],
        "vlm_revision": manifest_model["vlm_revision"],
        "d_vlm": manifest_model["d_vlm"],
    }
    print(
        f"Verified feature cache {cache.identity['artifact_id'][:12]} with "
        f"{cache.manifest['sample_count']} rows at {cache_dir} "
        f"({model_identity['vlm_id']}@{model_identity['vlm_revision']})"
    )


if __name__ == "__main__":
    main()
