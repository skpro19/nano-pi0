"""Compare queued and blocking evaluations of the same six production snapshots."""

from contextlib import contextmanager, suppress
import copy
import gc
import multiprocessing as mp
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback
from unittest.mock import patch

import torch

from nano_pi0 import rollout_parallel
from nano_pi0.benchmarking.resources import sample_resources
from nano_pi0.benchmarking.workload import load_workload, TRAIN_STEPS
from nano_pi0.training.checkpoint import read_checkpoint
from scripts import train

_STEPS = tuple(range(TRAIN_STEPS, 6 * TRAIN_STEPS + 1, TRAIN_STEPS))
_TIMEOUT = 1800


def _identity(job):
    return tuple(job[key] for key in ("task", "episode", "repeat", "env_seed", "policy_seed"))


class _TimedSlot:
    """Measure trial occupancy from assignment through the simulator's final reply."""

    def __init__(self, connection, timings):
        self.connection = connection
        self.poll = connection.poll
        self.timings = timings

    def send(self, value):
        if isinstance(value, dict):
            self.job = _identity(value)
            self.start = perf_counter()
        self.connection.send(value)

    def recv(self):
        kind, payload = self.connection.recv()
        if kind == "done":
            self.timings[self.job] = perf_counter() - self.start
        return kind, payload


def _evaluate(*, step, path, width):
    """Keep the CUDA policy local to one request, including load time in both arms."""
    started = perf_counter()
    if read_checkpoint(path)["global_step"] != step:
        raise RuntimeError(f"Wrong snapshot for step {step}")
    config, policy, jobs = load_workload(checkpoint=path)
    torch.cuda.synchronize()
    loaded = perf_counter()
    if len(jobs) != 40 or len({_identity(job) for job in jobs}) != 40:
        raise RuntimeError("Expected 40 distinct seeded rollout jobs")
    timings = {}
    workers = rollout_parallel._workers

    @contextmanager
    def timed_workers(count, settings, *, use_shared_memory=True, use_soft_reset=True):
        with workers(
            count,
            settings,
            use_shared_memory=use_shared_memory,
            use_soft_reset=use_soft_reset,
        ) as connections:
            yield [_TimedSlot(connection, timings) for connection in connections]

    with patch.object(rollout_parallel, "_workers", timed_workers):
        trials = rollout_parallel.evaluate_parallel(policy=policy, jobs=jobs, settings=config["rollout"],
                                            width=width, batch_size=width)
    finished = perf_counter()
    for job, trial in zip(jobs, trials, strict=True):
        if _identity(job) != _identity(trial):
            raise RuntimeError(f"Unexpected trial at step {step}")
        trial["trial_s"] = timings[_identity(job)]
    return {"step": step, "started": started, "finished": finished, "load_s": loaded - started,
            "rollout_s": finished - loaded, "evaluation_s": finished - started, "trials": trials,
            "successes": sum(t["success"] for t in trials), "env_steps": sum(t["steps"] for t in trials)}


def _worker(connection, width):
    """Isolate the evaluator and all spawned simulator children for failure cleanup."""
    os.setsid()
    with connection:
        try:
            connection.send("ready")
            while (request := connection.recv()) is not None:
                step, path = request
                result = _evaluate(step=step, path=path, width=width)
                gc.collect()
                torch.cuda.empty_cache()
                connection.send(result)
        except Exception:
            connection.send({"error": traceback.format_exc()})


def _receive(connection):
    """Bound startup and each outstanding evaluation, surfacing the child traceback."""
    if not connection.poll(_TIMEOUT):
        raise TimeoutError("Sustained evaluator timed out")
    try:
        result = connection.recv()
    except (EOFError, OSError) as exc:
        raise RuntimeError("Sustained evaluator disconnected") from exc
    if isinstance(result, dict) and "error" in result:
        raise RuntimeError(result["error"])
    return result


@contextmanager
def _evaluator(width):
    """Keep one fresh non-daemon evaluator alive for all six intervals of an arm."""
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    with parent, child:
        process = context.Process(target=_worker, args=(child, width), daemon=False)
        process.start()
        child.close()
        try:
            if _receive(parent) != "ready":
                raise RuntimeError("Invalid evaluator handshake")
            yield parent
            parent.send(None)
            process.join(timeout=30)
            if process.exitcode != 0:
                raise RuntimeError(f"Evaluator exit code: {process.exitcode}")
        finally:
            if process.exitcode != 0:
                # The evaluator may have hung or died while owning simulator workers.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                if process.is_alive():
                    process.kill()
            process.join()
            process.close()


def _arm(*, config, directory, mode, connection, record):
    """Queue at each save boundary, waiting immediately only for the blocking arm."""
    config = copy.deepcopy(config)
    root = directory / mode
    config["num_steps"] = _STEPS[-1]
    config["rollout"]["enabled"] = False
    config["validation"].update(enabled=True, every_n_steps=TRAIN_STEPS)
    config["checkpoint"].update(enabled=True, save_every_n_steps=TRAIN_STEPS,
                                save_dir=str(root / "checkpoints"))
    # Use the same local logging backend for both arms, even for W&B checkpoints.
    config["tensorboard"].update(enabled=True, log_dir=str(root / "tensorboard"))
    config["wandb"]["enabled"] = False
    save = train.CheckpointRun.save_step
    submitted = {}
    rows = []

    def collect():
        """Correlate replies in FIFO order and preserve the worker's completion clock."""
        row = _receive(connection)
        step = _STEPS[len(rows)]
        if row["step"] != step or step not in submitted:
            raise RuntimeError(f"Unexpected evaluation step {row['step']}, expected {step}")
        queued = submitted[step]
        # Outstanding includes the active evaluator; queue depth excludes it.
        outstanding = 1 + sum(previous["finished"] > queued for previous in rows)
        previous_save = rows[-1]["queued"] if rows else start
        row.update(queued=queued, queue_wait_s=row["started"] - queued, lag_s=row["finished"] - queued,
                   interval_s=queued - previous_save, outstanding=outstanding, queue_depth=outstanding - 1)
        rows.append(row)
        record(f"{mode}_evaluated_{step}", row)

    def checkpoint(run, *, step, **kwargs):
        """Link the atomic latest file before the next save can replace its inode."""
        if len(submitted) >= len(_STEPS) or step != _STEPS[len(submitted)]:
            raise RuntimeError(f"Unexpected training checkpoint step {step}")
        save(run, step=step, **kwargs)
        snapshot = directory / f"step-{step}.pt"
        if mode == "async":
            snapshot.hardlink_to(root / "checkpoints" / run.run_id / "latest.pt")
        while len(rows) < len(submitted) and connection.poll():
            collect()
        submitted[step] = perf_counter()
        connection.send((step, snapshot))
        record(f"{mode}_queued_{step}", {"step": step, "queued": submitted[step],
                                         "outstanding": len(submitted) - len(rows)})
        if mode == "sync":
            collect()

    with sample_resources() as samples, patch.object(train.CheckpointRun, "save_step", checkpoint):
        start = perf_counter()
        train.run_training(config=config, device=torch.device("cuda"))
        training_done = perf_counter()
        if tuple(submitted) != _STEPS:
            raise RuntimeError("Incomplete sustained training schedule")
        end = training_done
        record(f"{mode}_trained", {"training_s": training_done - start})
        while len(rows) < len(submitted):
            collect()
            end = perf_counter()

    return {"start": start, "training_done": training_done, "end": end,
            "training_s": training_done - start, "drain_s": end - training_done,
            "elapsed_s": end - start, "max_outstanding": max(r["outstanding"] for r in rows),
            "max_queue_depth": max(r["queue_depth"] for r in rows),
            "max_lag_s": max(r["lag_s"] for r in rows), "checkpoints": rows, "samples": samples}


def run_sustained(*, config, width, directory, record):
    """Measure six paired intervals; retain only JSON metrics after both arms finish."""
    if width not in (2, 4, 8, 16):
        raise ValueError("Expected width 2, 4, 8 or 16")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    result = {"width": width, "batch_size": width}
    with TemporaryDirectory(dir=directory) as temp:
        for mode in ("async", "sync"):
            # Avoid carrying a warmed evaluator CUDA context from one arm to the next.
            with _evaluator(width) as connection:
                result[mode] = _arm(config=config, directory=Path(temp), mode=mode,
                                    connection=connection, record=record)
            gc.collect()
            torch.cuda.empty_cache()
    reference = list(map(_identity, result["async"]["checkpoints"][0]["trials"]))
    for mode in ("async", "sync"):
        for row in result[mode]["checkpoints"]:
            if len(reference) != 40 or list(map(_identity, row["trials"])) != reference:
                raise RuntimeError(f"Inconsistent seeded trial coverage at {mode} step {row['step']}")
    return result
