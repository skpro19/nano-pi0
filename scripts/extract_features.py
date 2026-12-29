#!/usr/bin/env python3
"""Extract sharded frozen-VLM features from the canonical training dataset."""

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.nano_pi0 import NanoPi0
from nano_pi0.training.config import CONFIG_PATH, feature_cache_path, load_config
from nano_pi0.training.data import build_dataset
from nano_pi0.training.features import extract_feature_cache


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the training config and optional feature-cache output override."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--output", type=Path, help="Override vlm_feature_cache.directory from config")
    return parser.parse_args(argv)


def main(*, argv: list[str] | None = None):
    """Build the configured dataset and VLM, then publish a verified feature cache."""
    args = parse_args(argv=argv)
    config = load_config(path=args.config)
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    device = torch.device("cuda")
    dataset = build_dataset(config)
    model = NanoPi0(
        vlm_revision=config["vlm"]["revision"],
        **config["model"],
    ).to(device)
    model.eval()
    output_dir = args.output if args.output is not None else feature_cache_path(config["vlm_feature_cache"])
    manifest = extract_feature_cache(
        dataset=dataset,
        model=model,
        output_dir=output_dir,
        batch_size=config["batch_size"],
        shard_rows=config["vlm_feature_cache"]["shard_rows"],
        device=device,
    )
    print(
        f"Wrote {manifest['sample_count']} feature rows in {len(manifest['shards'])} shard(s) "
        f"to {output_dir} (artifact {manifest['artifact_id'][:12]})"
    )


if __name__ == "__main__":
    main()
