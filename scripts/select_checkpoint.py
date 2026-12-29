#!/usr/bin/env python3
"""Select the best checkpoint from LIBERO rollout evaluation results."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.checkpoint_evaluation import _atomic_write_json
from nano_pi0.checkpoint_selection import publish_selected_checkpoint, select_checkpoint


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse evaluation run directory, selection report path and optional publish target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        required=True,
        help="Evaluation run directory containing results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Selection report path (default: <evaluation-dir>/selection.json)",
    )
    parser.add_argument(
        "--publish",
        type=Path,
        help="Optional target path for an atomic verified copy of the selected checkpoint",
    )
    return parser.parse_args(argv)


def main(*, argv: list[str] | None = None):
    """Write the selection report and optionally publish the selected checkpoint."""
    args = parse_args(argv=argv)
    evaluation_dir = args.evaluation_dir
    results_path = evaluation_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    selection = select_checkpoint(results=results)
    output = args.output if args.output is not None else evaluation_dir / "selection.json"
    _atomic_write_json(path=output, value=selection)
    if args.publish is not None:
        publish_selected_checkpoint(selection=selection, destination=args.publish)
    selected = selection["selected"]
    print(
        f"Selected step {selected['step']} ({selected['checkpoint']}) "
        f"overall success {selected['overall']['success_rate']:.1%}; wrote {output}"
    )


if __name__ == "__main__":
    main()
