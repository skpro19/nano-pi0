"""Check a candidate S3 policy for a new set of paired behavioral tests."""

import argparse
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.agents/commands/vast-train/scripts'))

import backup
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.config import load_config


def parse_args(*, argv=None):
    """Accept an explicit run, not an arbitrary S3 URI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    return parser.parse_args(argv)


def main():
    """Check the policy schema, task set and revision before paying for a GPU."""
    run = parse_args().run
    if not re.fullmatch(r'[0-9_-]+', run):
        raise ValueError('Invalid run')
    config = load_config(path=ROOT / 'configs/vast-train.yaml')
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'best.pt'
        backup._aws('s3', 'cp', f's3://nano-pi0/checkpoints/{run}/best.pt', str(path), '--only-show-errors')
        state = read_checkpoint(path)
        # Older checkpoints predate execution-only width/batch_size settings.
        rollout_keys = tuple(key for key in config['rollout'] if key not in ('width', 'batch_size'))
        if (
            state['run_id'] != run
            or any(state['config'][k] != config[k] for k in ('dataset', 'model', 'vlm'))
            or any(
                state['config']['rollout'].get(key) != config['rollout'][key]
                for key in rollout_keys
            )
        ):
            raise ValueError('Unmatched workload')
        if not state['success_rate']:
            raise ValueError('No successful trials in candidate')
        checksum = backup.digest(path)
        target = ROOT / 'outputs' / 'benchmark-policies' / f'{checksum}.pt'
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(path.read_bytes())
        print('Step:', state['global_step'], 'nonzero candidate:', bool(state['success_rate']), 'SHA256:', checksum)


if __name__ == '__main__':
    main()
