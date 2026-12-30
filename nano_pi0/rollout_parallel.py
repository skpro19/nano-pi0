"""Run synchronous LIBERO rollouts with a single policy in the parent process."""

from contextlib import contextmanager
import multiprocessing as mp
import random
from time import monotonic
import traceback

import numpy as np
import torch

from nano_pi0.rollout import open_benchmark_episode, open_episode, prepare_inputs


_TIMEOUT_SECONDS = 180


def _run_trial(*, connection, job, settings):
    """Restore one trial and exchange observations for action prefixes until termination."""
    action_steps = settings["execute_action_steps"]
    max_env_steps = settings["max_env_steps"]
    random.seed(job["env_seed"])
    np.random.seed(job["env_seed"])
    if "state_index" in job:
        episode = open_benchmark_episode(
            demo_file=job["demo_file"],
            state_index=job["state_index"],
        )
    else:
        episode = open_episode(
            demo_file=job["demo_file"],
            episode_name=job["episode"],
        )
    with episode as (env, instruction, obs):
        steps = 0
        while steps < max_env_steps:
            instructions, cameras, states = prepare_inputs(obs=obs, instruction=instruction)
            # Send owned values over the pipe, not shared PyTorch storage handles.
            connection.send(("inputs", (instructions[0], tuple(c.numpy() for c in cameras), states.numpy())))
            actions = connection.recv()
            if actions.shape != (action_steps, env.action_dim):
                raise ValueError(f"Invalid action prefix shape: {actions.shape}")
            for action in actions:
                obs, _, _, _ = env.step(action)
                steps += 1
                if env._check_success():
                    return True, steps, "success"
                if steps >= max_env_steps:
                    break
        return False, steps, "step_limit"


def _worker(connection, settings):
    """Own at most one live simulator and reuse this process across trials."""
    with connection:
        torch.set_num_threads(1)
        try:
            while (job := connection.recv()) is not None:
                result = _run_trial(connection=connection, job=job, settings=settings)
                connection.send(("done", result))
        except EOFError:
            return
        except Exception:
            connection.send(("error", traceback.format_exc()))


def _join_workers(*, processes, timeout):
    """Share one shutdown deadline across the entire pool, even at width 16."""
    deadline = monotonic() + timeout
    for process in processes:
        process.join(timeout=max(0, deadline - monotonic()))


@contextmanager
def _workers(count, settings):
    """Spawn without inheriting CUDA state and reap all children even on a failed round."""
    context = mp.get_context("spawn")
    processes = []
    connections = []
    try:
        for _ in range(count):
            parent, child = context.Pipe()
            connections.append(parent)
            with child:
                process = context.Process(target=_worker, args=(child, settings))
                process.start()
                processes.append(process)
        yield connections
        for connection in connections:
            connection.send(None)
        _join_workers(processes=processes, timeout=10)
        for process in processes:
            if process.exitcode != 0:
                raise RuntimeError(f"Rollout worker did not exit cleanly: {process.exitcode}")
    finally:
        for connection in connections:
            connection.close()
        for process in processes:
            if process.is_alive():
                process.terminate()
        _join_workers(processes=processes, timeout=5)
        for process in processes:
            if process.is_alive():
                process.kill()
        _join_workers(processes=processes, timeout=5)
        for process in processes:
            process.close()


def _receive(*, connection, job):
    """Report hangs, simulator exceptions and unexpected process exits with trial identity."""
    if "state_index" in job:
        trial = f"{job['task']}/state_index {job['state_index']}"
    else:
        trial = f"{job['task']}/{job['episode']} repeat {job['repeat']}"
    if not connection.poll(_TIMEOUT_SECONDS):
        raise TimeoutError(f"Rollout worker timed out: {trial}")
    try:
        kind, payload = connection.recv()
    except (EOFError, OSError) as exc:
        raise RuntimeError(f"Rollout worker disconnected: {trial}") from exc
    if kind == "error":
        raise RuntimeError(f"Rollout worker failed: {trial}\n{payload}")
    return kind, payload


def _predict(*, policy, batch, action_steps, num_action_steps):
    """Combine singleton observations without combining the trials' random streams."""
    from nano_pi0.batch_inference import predict_batch

    inputs, generators = zip(*batch, strict=True)
    instructions, cameras, states = zip(*inputs, strict=True)
    actions = predict_batch(
        policy=policy,
        instructions=list(instructions),
        robot_states=torch.from_numpy(np.concatenate(states)),
        cam_obs=tuple(torch.from_numpy(np.concatenate(view)) for view in zip(*cameras, strict=True)),
        generators=list(generators),
        num_action_steps=num_action_steps,
    )
    if actions.ndim != 3 or actions.shape[0] != len(batch) or actions.shape[1] < action_steps:
        raise ValueError(f"Invalid predicted action shape: {actions.shape}")
    if not torch.isfinite(actions).all():
        raise ValueError("Predicted actions are not valid")
    return actions[:, :action_steps].detach().cpu().numpy()


def evaluate_parallel(*, policy, jobs, settings, width, batch_size, capture_first=False, batch_log=None):
    """Refill finished slots between synchronous rounds and return records in job order."""
    if (
        type(width) is not int
        or width < 1
        or type(batch_size) is not int
        or not 1 <= batch_size <= width
    ):
        raise ValueError("Expected a positive integer width and a batch_size between 1 and width")
    for key in ("execute_action_steps", "max_env_steps", "num_action_steps"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    action_steps = settings["execute_action_steps"]
    num_action_steps = settings["num_action_steps"]
    jobs = list(jobs)
    results = [dict(job) for job in jobs]
    pending = iter(enumerate(jobs))
    active = {}

    def assign(connection):
        """Start a new trial with a fresh device generator, or retire the slot."""
        item = next(pending, None)
        if item is not None:
            index, job = item
            generator = torch.Generator(device=policy["device"]).manual_seed(job["policy_seed"])
            active[connection] = index, generator
            connection.send(job)

    with _workers(min(width, len(jobs)), settings) as connections:
        for connection in connections:
            assign(connection)
        while active:
            ready = {}
            for connection in list(active):
                index, generator = active[connection]
                kind, payload = _receive(connection=connection, job=jobs[index])
                if kind == "done":
                    success, steps, reason = payload
                    results[index].update(success=success, steps=steps, exit_reason=reason)
                    del active[connection]
                    assign(connection)
                else:
                    ready[connection] = payload, generator

            # Wait for newly restored slots before issuing any actions for this round.
            for connection, (index, generator) in active.items():
                if connection not in ready:
                    _, inputs = _receive(connection=connection, job=jobs[index])
                    ready[connection] = inputs, generator
            slots = list(active)
            prefixes = []
            for start in range(0, len(slots), batch_size):
                group = slots[start:start + batch_size]
                batch = [ready[slot] for slot in group]
                if batch_log is not None:
                    # Record actual slot membership because finished slots refill between calls.
                    batch_log.append({
                        "call": len(batch_log),
                        "batch_size": len(batch),
                        "job_indices": [active[slot][0] for slot in group],
                    })
                prefixes.extend(_predict(
                    policy=policy,
                    batch=batch,
                    action_steps=action_steps,
                    num_action_steps=num_action_steps,
                ))
            for connection, prefix in zip(slots, prefixes, strict=True):
                if capture_first:
                    # Index by trial, not slot: a worker can serve several jobs.
                    index, _ = active[connection]
                    if "first_actions" not in results[index]:
                        results[index]["first_actions"] = prefix.tolist()
                connection.send(prefix)
    return results
