"""Bind automatic rollout evaluation to the completed training snapshot proof."""

import hashlib
import json
from pathlib import Path
import re

from nano_pi0.checkpoint_selection import evaluation_snapshots, select_checkpoint
from nano_pi0.constants import BENCHMARK_STATES
from nano_pi0.training.config import ROLLOUT_KEYS, dataset_paths
from workflow_common import digest


CORE_FILES = ('manifest.json', 'results.json', 'trials.jsonl', 'best_checkpoint.json')


def _evaluated_snapshots(*, proof: dict, config: dict) -> list[dict]:
    """Mirror the trainer's snapshot order and exclusion of the early safety save."""
    final = proof['global_step']
    interval = config['checkpoint']['save_every_n_steps']
    snapshots = []
    for snapshot in sorted(proof['snapshots'], key=lambda item: item['filename']):
        name = snapshot['filename']
        match = re.fullmatch(r'step_(\d{8})\.pt', name)
        if not match:
            raise ValueError(f'Invalid evaluation snapshot: {name}')
        step = int(match[1])
        if not 1 <= step <= final:
            raise ValueError(f'Evaluation snapshot outside training range: {name}')
        if step == 1 and interval != 1 and final != 1:
            continue
        snapshots.append({**snapshot, 'step': step, 'checkpoint_run_id': proof['run_name']})
    if not snapshots or snapshots[-1]['step'] != final:
        raise ValueError('Missing final evaluation snapshot')
    return evaluation_snapshots(
        snapshots=snapshots, num_evaluations=config['rollout']['num_evaluations']
    )


def _same_json(left, right) -> bool:
    """Compare JSON types too: Python treats true, 1 and 1.0 as equal."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _trial_summary(*, trials: list, tasks: dict, protocol: dict) -> dict:
    """Require each configured task/start exactly once and score its boolean outcome."""
    count = protocol['trials_per_task']
    if type(count) is not int or not 1 <= count <= BENCHMARK_STATES:
        raise ValueError('Invalid trials_per_task')
    missing = {(task, index) for task in tasks for index in range(count)}
    successes = dict.fromkeys(tasks, 0)
    for trial in trials:
        task, index, success = trial['task'], trial['state_index'], trial['success']
        if type(index) is not int or (task, index) not in missing:
            raise ValueError('Unexpected or duplicate evaluation task/state')
        missing.remove((task, index))
        if type(success) is not bool:
            raise ValueError('Expected boolean evaluation success')
        successes[task] += success
    if missing:
        raise ValueError('Missing evaluation task/state')

    def scores(wins, total):
        return {'successes': wins, 'trials': total, 'success_rate': wins / total}

    # Equal trial counts make the exact macro-average equal to the pooled rate.
    return {
        'per_task': {task: scores(wins, count) for task, wins in successes.items()},
        'overall': scores(sum(successes.values()), len(trials)),
    }


def _validate_reports(*, source: Path, proof: dict, config: dict) -> None:
    """Require the evaluator's actual manifest, results, selection and trial records."""
    manifest = json.loads((source / 'manifest.json').read_bytes())
    results = json.loads((source / 'results.json').read_bytes())
    best = json.loads((source / 'best_checkpoint.json').read_bytes())
    selection = select_checkpoint(results=results)
    if not _same_json(best, selection):
        raise ValueError('Best checkpoint does not match results ranking')
    tasks = dataset_paths(config['dataset'])
    # num_evaluations budgets post-training evaluation and is not part of the rollout trial protocol.
    protocol = {
        key: config['rollout'][key]
        for key in ROLLOUT_KEYS
        if key not in ('enabled', 'num_evaluations')
    }
    if results['run_id'] != proof['run_name'] or not _same_json(results['protocol'], protocol):
        raise ValueError('Wrong evaluation run or protocol')

    expected = _evaluated_snapshots(proof=proof, config=config)
    records = results['checkpoints']
    if len(records) != len(expected):
        raise ValueError('Evaluation results do not cover training snapshots')
    entries = []
    with (source / 'trials.jsonl').open() as stream:
        for index, (record, identity) in enumerate(zip(records, expected, strict=True)):
            step, sha = identity['step'], identity['sha256']
            name = f'checkpoints/checkpoint-{index:03d}-step-{step:08d}-{sha[:12]}.json'
            if (any(record[key] != value for key, value in identity.items())
                    or Path(record['checkpoint']).name != identity['filename']
                    or record['trials_file'] != name):
                raise ValueError('Evaluation results do not match training snapshot')
            entries.append({**identity, 'path': record['checkpoint']})
            detail = json.loads((source / name).read_bytes())
            trials = detail.pop('trials')
            if not _same_json(detail, record) or not _same_json(record['protocol'], protocol):
                raise ValueError(f'Inconsistent checkpoint detail or protocol: {name}')
            summary = _trial_summary(trials=trials, tasks=tasks, protocol=protocol)
            if not _same_json(record['summary'], summary):
                raise ValueError(f'Inconsistent evaluation summary: {name}')
            for trial in trials:
                if (not _same_json(trial, json.loads(stream.readline()))
                        or trial['evaluation_run_id'] != proof['run_name']
                        or trial['checkpoint_run_id'] != proof['run_name']
                        or trial['checkpoint_name'] != identity['filename']
                        or trial['checkpoint_step'] != step or trial['checkpoint_sha256'] != sha):
                    raise ValueError(f'Inconsistent evaluation trials: {name}')
        if stream.readline():
            raise ValueError('Unexpected extra evaluation trials')
    expected_manifest = {**results, 'checkpoints': entries}
    if not _same_json(manifest, expected_manifest):
        raise ValueError('Evaluation manifest does not match training snapshots and results')


def evaluation_proof(*, source: Path, proof: dict, config: dict) -> dict:
    """Hash core reports and fold sorted detail filenames and digests into one hash."""
    hashes = {f'{Path(name).stem}_sha256': digest(source / name) for name in CORE_FILES}
    grouped = hashlib.sha256()
    for path in sorted((source / 'checkpoints').glob('*.json')):
        grouped.update(f'{path.name}\0{digest(path)}\n'.encode())
    hashes['checkpoints_sha256'] = grouped.hexdigest()
    if 'evaluation' in proof and hashes != proof['evaluation']:
        raise ValueError('SHA-256 mismatch for evaluation artifacts')
    try:
        _validate_reports(source=source, proof=proof, config=config)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Malformed evaluation artifacts') from error
    return hashes
