"""Require the complete paired experiment and a byte-verified backup before release."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.agents/commands/vast-train/scripts'))

import backup
from scripts.compare_rollouts import CASES, timing


def parse_args(*, argv=None):
    """Read identifiers pinned by the local supervisor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    for name in ('run', 'commit', 'gpu', 'instance'):
        parser.add_argument(f'--{name}', required=True)
    return parser.parse_args(argv)


def validate(*, cases, proof, run):
    """Require the same checkpoint and trial identities, not identical outcomes."""
    if proof['run_name'] != run or proof['global_step'] != 800 or set(cases) != set(CASES):
        raise ValueError('Wrong baseline or case set')
    identities = None
    summary = {}
    for name, (width, batch, concurrent) in CASES.items():
        row = cases[name]
        if (row['case'], row['width'], row['batch_size'], row['concurrent']) != (name, width, batch, concurrent):
            raise ValueError(f'Wrong case settings: {name}')
        if row['checkpoint_sha256'] != proof['sha256'] or not row['samples']:
            raise ValueError(f'Wrong checkpoint or missing samples: {name}')
        ids = [(t['task'], t['episode'], t['repeat'], t['env_seed'], t['policy_seed']) for t in row['trials']]
        if len(ids) != 40 or len(set(ids)) != 40 or (identities is not None and ids != identities):
            raise ValueError(f'Trial mismatch: {name}')
        if any(not 1 <= t['steps'] <= 300 for t in row['trials']):
            raise ValueError(f'Invalid trial length: {name}')
        identities = ids
        values = timing(training=row['training'], begin=row['rollout_start'], end=row['rollout_end'],
                        concurrent=concurrent)
        if any(row[key] != value for key, value in values.items()):
            raise ValueError(f'Timing mismatch: {name}')
        summary[name] = {
            **values, 'training_s': row['training']['train_s'],
            'steps': sum(t['steps'] for t in row['trials']),
            'successes': sum(t['success'] for t in row['trials']),
        }
    return summary


def main():
    """Upload all raw measurements together and read back the complete object."""
    args = parse_args()
    proof = json.loads((args.directory / 'proof.json').read_text())
    cases = {name: json.loads((args.directory / f'{name}.json').read_text()) for name in CASES}
    if any(row['gpu'] != args.gpu or row['commit'] != args.commit for row in cases.values()):
        raise ValueError('Wrong device or revision')
    summary = validate(cases=cases, proof=proof, run=args.run)
    report = args.directory / 'comparison.json'
    report.write_text(json.dumps({
        'run': args.run, 'instance': args.instance, 'gpu': args.gpu, 'commit': args.commit,
        'proof': proof, 'summary': summary, 'cases': cases,
    }, allow_nan=False))
    uri = f's3://nano-pi0/runs/{args.run}/comparison.json'
    backup._aws('s3', 'cp', str(report), uri, '--only-show-errors')
    if backup._s3_digest(uri) != backup.digest(report):
        raise RuntimeError('Comparison backup mismatch')
    print('Verified', uri)


if __name__ == '__main__':
    main()
