"""Run the matched scaling, behavior and sustained scheduling studies on one GPU."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
from time import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nano_pi0.benchmarking import candidate


def parse_args(*, argv=None):
    """Accept only the driver's frozen follow-up workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    return parser.parse_args(argv)


def choose_width(scaling):
    """Prefer paired outcomes within repeat drift; do not call timing alone equivalence."""
    complete = [row for row in scaling['selection']['widths'] if row['complete'] and row['width'] > 1]
    if not complete:
        raise RuntimeError('No parallel width completed both blocks')
    drift = scaling['sequential_repeat_drift']
    limit = len(drift.get('success_disagreement_ids', []))
    matched = []
    for row in complete:
        pairs = [case['comparison'] for case in scaling['cases'] if case['width'] == row['width']]
        if drift['available'] and len(pairs) == 2 and all(
            pair and pair.get('first_action_compared_trials') == 40
            and pair['first_action_max_abs_delta'] <= drift['first_action_max_abs_delta']
            and pair['termination_step_changed_count'] <= drift['termination_step_changed_count']
            and len(pair['success_disagreement_ids']) <= limit for pair in pairs
        ):
            matched.append(row)
    winner = min(matched or complete, key=lambda row: row['median_elapsed_s'])
    return {'width': winner['width'], 'matched_widths': [r['width'] for r in matched],
            'reference_disagreements': limit, 'timing_only': not matched or scaling['zero_successes_detail']['sequential_zero']}


def publish(*, path, data):
    """Keep periodic S3 sync from observing partially written JSON."""
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def main():
    """Publish an early supervised checkpoint and keep the runner alive through both arms."""
    args = parse_args()
    if args.config.read_bytes() != candidate.CONFIG.read_bytes():
        raise ValueError('Expected the pinned follow-up configuration')
    candidate.check_policy(candidate.REMOTE_POLICY)
    import torch
    from nano_pi0.benchmarking.scaling import run_scaling
    from nano_pi0.benchmarking.sustained import run_sustained
    from scripts import train

    config = train.load_config(path=args.config)
    # Bootstrap is outside the comparison. Its run owns backups and TensorBoard.
    train.train(config_path=args.config)
    directory, = (ROOT / config['tensorboard']['log_dir']).iterdir()
    gc.collect()
    torch.cuda.empty_cache()
    report = {
        'run': directory.name, 'policy_sha256': candidate.SHA256,
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,driver_version',
                                        '--format=csv,noheader'], text=True).strip(),
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'started': time(),
    }

    def record(label, payload):
        """Save durable per-event progress and emit a short watcher line."""
        event = {'time': time(), 'label': label, 'data': payload}
        with (directory / 'progress.jsonl').open('a', encoding='utf-8') as stream:
            print(json.dumps(event, allow_nan=False), file=stream)
        info = ' '.join(f'{k}={payload[k]}' for k in ('block', 'width', 'step', 'outstanding', 'successes') if k in payload)
        print(f'Follow-up: {label} {info}', flush=True)

    scaling = run_scaling(checkpoint=candidate.REMOTE_POLICY, record=record)
    publish(path=directory / 'scaling.json', data=scaling)
    report['scaling'] = scaling
    report['choice'] = choose_width(scaling)
    record('sustained_start', report['choice'])
    gc.collect()
    torch.cuda.empty_cache()
    report['sustained'] = run_sustained(config=config, width=report['choice']['width'],
                                        directory=ROOT / 'outputs/sustained', record=record)
    report['finished'] = time()
    publish(path=directory / 'followup.json', data=report)
    record('study_finished', report['choice'])


if __name__ == '__main__':
    main()
