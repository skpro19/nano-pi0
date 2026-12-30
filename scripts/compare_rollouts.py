"""Compare one fixed evaluation and one training interval, serial or overlapping."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# (environment count, inference batch size, overlap training)
CASES = {
    'E1': (1, 1, False),
    'E2': (4, 1, False),
    'E3': (4, 4, False),
    'E4': (1, 1, True),
    'E5': (4, 4, True),
    'E6': (1, 1, False),
}


def parse_args(*, argv=None):
    """Select one case for an isolated process and CUDA context."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    return parser.parse_args(argv)


def sequential(*, policy, jobs, settings):
    """Replay the same per-trial random streams as the in-training evaluation."""
    import numpy as np
    import torch
    from nano_pi0.rollout import open_episode, run_episode

    results = []
    for job in jobs:
        random.seed(job['env_seed'])
        np.random.seed(job['env_seed'])
        with open_episode(demo_file=job['demo_file'], episode_name=job['episode']) as (env, text, obs):
            torch.manual_seed(job['policy_seed'])
            success, steps, reason = run_episode(
                env=env, instruction=text, obs=obs, policy=policy,
                num_action_steps=settings['num_action_steps'],
                execute_action_steps=settings['execute_action_steps'], max_env_steps=settings['max_env_steps'],
            )
        results.append({**job, 'success': success, 'steps': steps, 'exit_reason': reason})
    return results


def train(config, ready, start, sender):
    """Keep training isolated from the evaluation model, including its random streams."""
    from nano_pi0.benchmarking.workload import train_interval

    with sender:
        sender.send(train_interval(config=config, ready=ready, start=start))


def timing(*, training, begin, end, concurrent):
    """Include the tail of the slower workload and reject missing or false overlap."""
    first, last = training['train_start'], training['train_end']
    overlap = max(0, min(last, end) - max(first, begin))
    if first >= last or begin >= end or len(training['validations']) != 1:
        raise RuntimeError('Missing validation or invalid times')
    if training['steps'] != 200 or (overlap > 0) != concurrent or (not concurrent and last > begin):
        raise RuntimeError('Unexpected workload or scheduling')
    return {'rollout_start': begin, 'rollout_end': end, 'rollout_s': end - begin,
            'overlap_s': overlap, 'elapsed_s': max(last, end) - min(first, begin)}


def measure(*, case, config, policy, jobs):
    """Synchronize model readiness before the timed training/evaluation pair."""
    import torch
    from nano_pi0.rollout_parallel import evaluate_parallel
    from nano_pi0.benchmarking.resources import sample_resources

    width, batch, concurrent = CASES[case]
    ctx = mp.get_context('spawn')
    ready, start = ctx.Event(), ctx.Event()
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=train, args=(config, ready, start, sender))
    process.start()
    sender.close()
    try:
        while not ready.wait(1):
            if not process.is_alive():
                raise RuntimeError('Training initialization failed')
        with sample_resources() as samples:
            start.set()
            training = None if concurrent else receiver.recv()
            begin = perf_counter()
            kwargs = dict(policy=policy, jobs=jobs, settings=config['rollout'])
            if width == 1:
                results = sequential(**kwargs)
            else:
                results = evaluate_parallel(**kwargs, width=width, batch_size=batch)
            torch.cuda.synchronize()
            end = perf_counter()
            if concurrent:
                training = receiver.recv()
        process.join(timeout=60)
        if process.exitcode != 0 or len(results) != 40:
            raise RuntimeError('Incomplete training or evaluation')
        return {
            'case': case, 'width': width, 'batch_size': batch, 'concurrent': concurrent,
            'training': training, 'trials': results, 'samples': samples,
            **timing(training=training, begin=begin, end=end, concurrent=concurrent),
        }
    finally:
        receiver.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join()


def main():
    """Warm the policy once, then write one atomic result for this case."""
    args = parse_args()
    from nano_pi0.benchmarking.workload import load_workload

    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    config, policy, jobs = load_workload(checkpoint=args.checkpoint)
    sequential(policy=policy, jobs=jobs[:1], settings={**config['rollout'], 'max_env_steps': 10})
    result = measure(case=args.case, config=config, policy=policy, jobs=jobs)
    result.update(commit=commit, gpu=gpu)
    result['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, allow_nan=False))
    temporary.replace(args.output)
    print(args.case, 'complete', result['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
