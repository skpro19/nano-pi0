"""Run synchronous LIBERO rollouts with a single policy in the parent process."""

from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
import multiprocessing as mp
from multiprocessing import shared_memory
import random
from time import monotonic
import traceback

import numpy as np
import torch

from nano_pi0.rollout import BenchmarkEnvPool, open_benchmark_episode, open_episode, prepare_inputs


_TIMEOUT_SECONDS = 180
_STEP_KEYS = ("execute_action_steps", "max_env_steps", "num_action_steps")


def _validate_step_settings(*, settings):
    """Require positive integer rollout step settings."""
    for key in _STEP_KEYS:
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")


class _SharedObservationWriter:
    """Reuse one shared-memory buffer per worker to avoid pickling camera frames over pipes."""

    def __init__(self):
        self._shm = None
        self._size = 0

    def write(self, *, instruction: str, cameras: tuple[torch.Tensor, ...], states: torch.Tensor) -> dict:
        """Pack camera and state arrays into shared memory and return lightweight metadata."""
        camera_arrays = [np.ascontiguousarray(camera.numpy()) for camera in cameras]
        state_array = np.ascontiguousarray(states.numpy())
        arrays = [*camera_arrays, state_array]
        total_bytes = sum(array.nbytes for array in arrays)
        if self._shm is None or total_bytes > self._size:
            self.close()
            self._size = max(total_bytes, 1)
            self._shm = shared_memory.SharedMemory(create=True, size=self._size)
        offset = 0
        camera_meta = []
        for array in camera_arrays:
            end = offset + array.nbytes
            self._shm.buf[offset:end] = memoryview(array).cast("B")
            camera_meta.append((offset, array.shape, array.dtype.str))
            offset = end
        end = offset + state_array.nbytes
        self._shm.buf[offset:end] = memoryview(state_array).cast("B")
        state_meta = (offset, state_array.shape, state_array.dtype.str)
        return {
            "shm_name": self._shm.name,
            "instruction": instruction,
            "cameras": camera_meta,
            "state": state_meta,
        }

    def close(self):
        """Close and unlink this worker's shared-memory segment."""
        if self._shm is None:
            return
        shm = self._shm
        self._shm = None
        self._size = 0
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


class _SharedObservationReader:
    """Cache parent-side shared-memory handles and clean up orphaned segments on teardown."""

    def __init__(self):
        self._handles = {}

    def read(self, *, payload: dict):
        """Copy camera and state arrays out of a worker's shared-memory segment."""
        name = payload["shm_name"]
        shm = self._handles.get(name)
        if shm is None:
            shm = shared_memory.SharedMemory(name=name, create=False)
            self._handles[name] = shm
        cameras = tuple(
            np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=shm.buf, offset=offset).copy()
            for offset, shape, dtype_str in payload["cameras"]
        )
        state_offset, state_shape, state_dtype = payload["state"]
        state = np.ndarray(
            state_shape,
            dtype=np.dtype(state_dtype),
            buffer=shm.buf,
            offset=state_offset,
        ).copy()
        return payload["instruction"], cameras, state

    def close(self, *, unlink_orphans: bool = False):
        """Close cached parent handles and optionally unlink segments left by killed workers."""
        handles = list(self._handles.values())
        self._handles.clear()
        for shm in handles:
            try:
                shm.close()
            finally:
                if unlink_orphans:
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass


def _run_trial(*, connection, job, settings, shm_writer=None, env_pool=None):
    """Restore one trial and exchange observations for action prefixes until termination."""
    action_steps = settings["execute_action_steps"]
    max_env_steps = settings["max_env_steps"]
    random.seed(job["env_seed"])
    np.random.seed(job["env_seed"])
    if "state_index" in job:
        if env_pool is not None:
            episode = nullcontext(env_pool.open(
                demo_file=job["demo_file"],
                state_index=job["state_index"],
            ))
        else:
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
            if shm_writer is not None:
                payload = shm_writer.write(
                    instruction=instructions[0],
                    cameras=cameras,
                    states=states,
                )
                connection.send(("inputs_shm", payload))
            else:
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


def _worker(connection, settings, use_shared_memory=False, use_soft_reset=False):
    """Own at most one live simulator and reuse this process across trials."""
    shm_writer = _SharedObservationWriter() if use_shared_memory else None
    env_pool = BenchmarkEnvPool() if use_soft_reset else None
    try:
        with connection:
            torch.set_num_threads(1)
            try:
                while (job := connection.recv()) is not None:
                    result = _run_trial(
                        connection=connection,
                        job=job,
                        settings=settings,
                        shm_writer=shm_writer,
                        env_pool=env_pool,
                    )
                    connection.send(("done", result))
            except EOFError:
                return
            except Exception:
                connection.send(("error", traceback.format_exc()))
    finally:
        if env_pool is not None:
            env_pool.close()
        if shm_writer is not None:
            shm_writer.close()


def _join_workers(*, processes, timeout):
    """Share one shutdown deadline across the entire pool, even at width 16."""
    deadline = monotonic() + timeout
    for process in processes:
        process.join(timeout=max(0, deadline - monotonic()))


@contextmanager
def _workers(count, settings, *, use_shared_memory=False, use_soft_reset=False):
    """Spawn without inheriting CUDA state and reap all children even on a failed round."""
    context = mp.get_context("spawn")
    processes = []
    connections = []
    try:
        for _ in range(count):
            parent, child = context.Pipe()
            connections.append(parent)
            with child:
                process = context.Process(
                    target=_worker,
                    args=(child, settings, use_shared_memory, use_soft_reset),
                )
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


class RolloutPool:
    """Keep spawned rollout workers, cached envs, and shared-memory readers alive across checkpoints."""

    def __init__(
        self,
        *,
        width: int,
        settings: dict,
        use_shared_memory: bool = True,
        use_soft_reset: bool = True):
        if type(width) is not int or width < 1:
            raise ValueError("Expected a positive integer width")
        if type(use_shared_memory) is not bool:
            raise ValueError("use_shared_memory must be a boolean")
        if type(use_soft_reset) is not bool:
            raise ValueError("use_soft_reset must be a boolean")
        _validate_step_settings(settings=settings)
        self.width = width
        self.settings = {key: settings[key] for key in _STEP_KEYS}
        self.use_shared_memory = use_shared_memory
        self.use_soft_reset = use_soft_reset
        self._stack = None
        self._connections = None
        self._reader = _SharedObservationReader()
        self._broken = False

    def __enter__(self):
        self._stack = ExitStack()
        return self

    def acquire(self, *, count: int):
        """Lazily spawn the pool on first use and return the requested slice of worker pipes."""
        if self._stack is None:
            raise RuntimeError("RolloutPool must be entered as a context manager")
        if self._broken:
            raise RuntimeError("RolloutPool cannot be reused after an error")
        if count > self.width:
            raise ValueError(f"Requested {count} workers, but RolloutPool width is {self.width}")
        if self._connections is None:
            self._connections = self._stack.enter_context(_workers(
                self.width,
                self.settings,
                use_shared_memory=self.use_shared_memory,
                use_soft_reset=self.use_soft_reset,
            ))
        return self._connections[:count]

    def mark_broken(self):
        """Prevent reuse and force immediate teardown when a worker fails or times out."""
        self._broken = True

    def __exit__(self, exc_type, exc, tb):
        stack = self._stack
        self._stack = None
        self._connections = None
        try:
            if stack is not None:
                if exc_type is None and self._broken:
                    # Trigger _workers' finally cleanup without sending None to a wedged worker.
                    stack.__exit__(RuntimeError, RuntimeError("RolloutPool marked broken"), None)
                else:
                    stack.__exit__(exc_type, exc, tb)
        finally:
            self._reader.close(unlink_orphans=True)
        return False


def _receive(*, connection, job, shm_reader=None):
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
    if kind == "inputs_shm":
        if shm_reader is None:
            raise RuntimeError("Received shared-memory observation without an active reader")
        return "inputs", shm_reader.read(payload=payload)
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


def _build_scheduler(*, jobs, connections, sticky_task_routing: bool):
    """Return a per-connection next-job picker using sequential or sticky task-pinned routing."""
    if not sticky_task_routing:
        pending = iter(enumerate(jobs))
        return lambda _connection: next(pending, None)

    task_queues = {}
    for index, job in enumerate(jobs):
        task_queues.setdefault(job["task"], deque()).append((index, job))
    tasks = list(task_queues)
    # Pin each worker deterministically to one task so warm envs are never evicted when width >= tasks.
    slot_task = {
        connection: tasks[slot_index % len(tasks)]
        for slot_index, connection in enumerate(connections)
    }
    overflow_tasks = deque(tasks[len(connections):])

    def next_job(connection):
        primary = task_queues[slot_task[connection]]
        if primary:
            return primary.popleft()
        # Only pull from overflow tasks that had no dedicated worker (when width < num_tasks).
        while overflow_tasks:
            overflow_name = overflow_tasks[0]
            if task_queues[overflow_name]:
                slot_task[connection] = overflow_name
                overflow_tasks.popleft()
                return task_queues[overflow_name].popleft()
            overflow_tasks.popleft()
        return None

    return next_job


def evaluate_parallel(
    *,
    policy,
    jobs,
    settings,
    width,
    batch_size,
    capture_first=False,
    batch_log=None,
    pool: RolloutPool | None = None,
    use_shared_memory: bool = True,
    use_soft_reset: bool = True,
    sticky_task_routing: bool = True):
    """Refill finished slots between synchronous rounds and return records in job order."""
    if (
        type(width) is not int
        or width < 1
        or type(batch_size) is not int
        or not 1 <= batch_size <= width
    ):
        raise ValueError("Expected a positive integer width and a batch_size between 1 and width")
    for name, value in (
        ("use_shared_memory", use_shared_memory),
        ("use_soft_reset", use_soft_reset),
        ("sticky_task_routing", sticky_task_routing),
    ):
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
    _validate_step_settings(settings=settings)
    action_steps = settings["execute_action_steps"]
    num_action_steps = settings["num_action_steps"]
    jobs = list(jobs)
    if not jobs:
        return []
    results = [dict(job) for job in jobs]
    active = {}

    slot_count = min(width, len(jobs))
    if pool is not None:
        if any(pool.settings[key] != settings[key] for key in _STEP_KEYS):
            raise ValueError("RolloutPool settings do not match evaluation settings")
        pool_context = None
        connections = pool.acquire(count=slot_count)
        shm_reader = pool._reader
    else:
        pool_context = _workers(
            slot_count,
            settings,
            use_shared_memory=use_shared_memory,
            use_soft_reset=use_soft_reset,
        )
        shm_reader = _SharedObservationReader()

    try:
        with ExitStack() as stack:
            if pool_context is not None:
                connections = stack.enter_context(pool_context)
            next_job = _build_scheduler(
                jobs=jobs,
                connections=connections,
                sticky_task_routing=sticky_task_routing,
            )

            def assign(connection):
                """Start a new trial with a fresh device generator, or retire the slot."""
                item = next_job(connection)
                if item is not None:
                    index, job = item
                    generator = torch.Generator(device=policy["device"]).manual_seed(job["policy_seed"])
                    active[connection] = index, generator
                    connection.send(job)

            for connection in connections:
                assign(connection)
            while active:
                ready = {}
                for connection in list(active):
                    index, generator = active[connection]
                    kind, payload = _receive(
                        connection=connection,
                        job=jobs[index],
                        shm_reader=shm_reader,
                    )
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
                        _, inputs = _receive(
                            connection=connection,
                            job=jobs[index],
                            shm_reader=shm_reader,
                        )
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
    except BaseException:
        if pool is not None:
            pool.mark_broken()
        raise
    finally:
        if pool is None:
            shm_reader.close(unlink_orphans=True)
    return results
