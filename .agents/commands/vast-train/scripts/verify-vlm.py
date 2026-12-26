#!/usr/bin/env python3
"""Download and verify the pinned Hugging Face VLM snapshot before launch."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    return parser.parse_args(argv)


def main(*, argv: list[str] | None = None) -> int:
    args = parse_args(argv=argv)
    snapshot = snapshot_download(repo_id=MODEL_ID, revision=args.revision)
    if Path(snapshot).name != args.revision:
        raise ValueError(f"Resolved snapshot does not match pinned revision {args.revision}")
    print(f"Verified {MODEL_ID}@{args.revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
