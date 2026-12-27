"""Inspect or reconcile one exact iteration without launching a new rental."""

import argparse
import json
import os
from pathlib import Path
import sys

from supervisor import pending, reconcile
from training_control import control
from workflow_common import Blocked, Journal, REPO, lock, redact

ROOT = REPO / '.vast-train-local/runs'


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Require an explicit saved iteration; never infer a target from recency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'recover', 'stop'))
    parser.add_argument('directory', type=Path)
    return parser.parse_args(argv)


def operate(*, action: str, directory: Path) -> None:
    """Read state under the same exclusive lease as the driver for all mutations."""
    directory = directory.resolve(strict=True)
    if directory.parent.parent != ROOT.resolve() or not (directory / 'state.json').is_file():
        raise Blocked('Expected a saved iteration directory under .vast-train-local/runs')
    journal = Journal(directory=directory)
    if action == 'status':
        state = json.loads((directory / 'state.json').read_text())
        control(action=action, directory=directory, state=state, journal=journal)
        return
    with lock(directory / 'driver.lock'):
        state = json.loads((directory / 'state.json').read_text())
        if json.loads((directory / 'manifest.json').read_text())['id'] != directory.name:
            raise Blocked('Manifest does not match iteration')
        if state.get('training_launch_requested') is True:
            control(action=action, directory=directory, state=state, journal=journal)
        elif pending(state):
            reconcile(directory=directory, state=state, journal=journal)
            print(f"Pre-launch reconciliation: {state['failure_cleanup']}")
        else:
            print('No outstanding provisional rental recorded.')


def main(*, argv: list[str] | None = None) -> int:
    """Keep failures concise; never expose provider output or setup values."""
    os.umask(0o077)
    args = parse_args(argv=argv)
    try:
        operate(action=args.action, directory=args.directory)
    except Blocked as error:
        print(f'Blocked: {redact(str(error))}', file=sys.stderr)
        return 1
    except (ValueError, KeyError, TypeError, OSError):
        print('Blocked: missing or malformed lifecycle evidence; inspect local diagnostics.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
