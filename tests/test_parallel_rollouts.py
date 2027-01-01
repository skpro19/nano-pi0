"""Exercise the spawned rollout protocol without LIBERO, a checkpoint or CUDA."""

from contextlib import contextmanager, nullcontext
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import random
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from nano_pi0 import batch_inference, rollout_parallel


_SETTINGS = {"execute_action_steps": 10, "max_env_steps": 300, "num_action_steps": 10}


def _job(index):
    return {"task": "fake", "episode": str(index), "demo_file": "fake.h5", "repeat": 0,
            "env_seed": 100 + index, "policy_seed": 200 + index}


class _Environment:
    action_dim = 1

    def __init__(self, index):
        self.index = index
        self.steps = 0
        self.success_step = [301, 1, 11, 10, 300][index]

    def observation(self):
        image = np.full((2, 2, 3), self.index, dtype=np.uint8)
        return {"robot0_gripper_qpos": np.array([self.steps, self.index]),
                "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.zeros(4),
                "agentview_image": image, "robot0_eye_in_hand_image": image + 1}

    def step(self, action):
        if action[0] != self.steps:
            raise AssertionError("Expected a fresh ten-action prefix")
        self.steps += 1
        return self.observation(), 0, True, {}

    def _check_success(self):
        return self.steps == self.success_step


@contextmanager
def _episode(*, demo_file, episode_name):
    """Check that every restoration, including slot reuse, resets both simulator RNGs."""
    index = int(episode_name)
    if index < 0:
        raise ValueError("bad demo")
    seed = _job(index)["env_seed"]
    if random.random() != random.Random(seed).random() or np.random.rand() != np.random.RandomState(seed).rand():
        raise AssertionError("Wrong simulator seed")
    env = _Environment(index)
    yield env, episode_name, env.observation()


def _fake_worker(connection, settings, use_shared_memory=False, use_soft_reset=False):
    """Install the fake inside the spawned interpreter, leaving the real IPC loop intact."""
    with patch.object(rollout_parallel, "open_episode", _episode):
        rollout_parallel._worker(connection, settings, use_shared_memory, use_soft_reset)


def _pid_worker(connection, settings, use_shared_memory=False, use_soft_reset=False):
    """Record the worker PID in the episode instruction so tests can verify pool reuse."""
    @contextmanager
    def episode_with_pid(*, demo_file, episode_name):
        with _episode(demo_file=demo_file, episode_name=episode_name) as (env, _, obs):
            yield env, f"{episode_name}:{os.getpid()}", obs

    with patch.object(rollout_parallel, "open_episode", episode_with_pid):
        rollout_parallel._worker(connection, settings, use_shared_memory, use_soft_reset)


class ParallelRolloutsTest(unittest.TestCase):
    def test_rounds_and_random_streams(self):
        jobs = [_job(i) for i in range(5)]
        for batch_size in (1, 4):
            expected = [torch.Generator().manual_seed(job["policy_seed"]) for job in jobs]
            batches = []

            def predict(*, policy, instructions, robot_states, cam_obs, generators,
                        num_action_steps):
                self.assertEqual(num_action_steps, 10)
                batches.append(len(instructions))
                for row, name in enumerate(instructions):
                    index = int(name)
                    self.assertEqual(robot_states[row, 1], index)
                    self.assertEqual(cam_obs[0][row, 0, 0, 0], index)
                    self.assertEqual(cam_obs[1][row, 0, 0, 0], index + 1)
                    self.assertEqual(torch.rand((), generator=generators[row]),
                                     torch.rand((), generator=expected[index]))
                actions = robot_states[:, :1] + torch.arange(50)
                actions[:, 10:] = -1
                return actions.unsqueeze(-1)

            with patch.object(rollout_parallel, "_worker", _fake_worker), patch.object(batch_inference, "predict_batch", predict):
                results = rollout_parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=jobs,
                                                     settings=_SETTINGS, width=4, batch_size=batch_size)
            self.assertEqual(max(batches), batch_size)
            self.assertEqual(sum(batches), 64)
            self.assertEqual(results, [
                {**job, "success": i != 0, "steps": steps, "exit_reason": "success" if i else "step_limit"}
                for i, (job, steps) in enumerate(zip(jobs, [300, 1, 11, 10, 300], strict=True))
            ])

    def test_widths_and_first_actions(self):
        """Exercise full pools and slot reuse without starting sixteen simulators."""
        for width in (1, 2, 4, 8, 16):
            for batch_size in sorted({1, width}):
                with self.subTest(width=width, batch_size=batch_size):
                    jobs = [_job(i) for i in range(width + 1)]
                    slots = [Mock() for _ in range(width)]
                    for i, slot in enumerate(slots):
                        # Give the first slot a second trial after two rounds.
                        replies = [("inputs", i), ("inputs", -1), ("done", (True, 11, "success"))]
                        if i == 0:
                            replies.extend([("inputs", width), ("done", (True, 1, "success"))])
                        slot.recv.side_effect = replies

                    def predict(*, policy, batch, action_steps, num_action_steps):
                        self.assertEqual(num_action_steps, 10)
                        return np.array([np.full((action_steps, 2), i, dtype=np.float32) for i, _ in batch])

                    with (
                        patch.object(rollout_parallel, "_workers", return_value=nullcontext(slots)) as workers,
                        patch.object(rollout_parallel, "_predict", side_effect=predict) as predictions,
                    ):
                        results = rollout_parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=jobs,
                                                                      settings=_SETTINGS, width=width,
                                                             batch_size=batch_size, capture_first=True)
                    workers.assert_called_once_with(
                        width, _SETTINGS, use_shared_memory=True, use_soft_reset=True
                    )
                    sizes = [len(call.kwargs["batch"]) for call in predictions.call_args_list]
                    self.assertEqual(sizes, [batch_size] * (2 * width // batch_size) + [1])
                    for i, record in enumerate(json.loads(json.dumps(results))):
                        self.assertEqual(record["first_actions"], [[float(i), float(i)]] * 10)
                        self.assertNotIn("first_actions", jobs[i])

    def test_worker_honors_configured_step_limits(self):
        """Stop mid-prefix at max_env_steps instead of executing extra actions."""
        env = _Environment(0)
        settings = {"execute_action_steps": 3, "max_env_steps": 5, "num_action_steps": 10}

        class Connection:
            def send(self, message):
                pass

            def recv(self):
                return np.array([[env.steps + k] for k in range(3)], dtype=np.float32)

        @contextmanager
        def episode(*, demo_file, episode_name):
            yield env, episode_name, env.observation()

        with patch.object(rollout_parallel, "open_episode", episode):
            result = rollout_parallel._run_trial(
                connection=Connection(), job=_job(0), settings=settings)
        self.assertEqual(env.steps, 5)
        self.assertEqual(result, (False, 5, "step_limit"))

    def test_invalid_pool_sizes(self):
        for width, batch_size in [(0, 1), (1, 2), (4, 0), (4, 5), (2.5, 1)]:
            with self.assertRaisesRegex(ValueError, "width"):
                rollout_parallel.evaluate_parallel(policy={}, jobs=[], settings=_SETTINGS,
                                               width=width, batch_size=batch_size)

    def test_worker_error_and_timeout_reap_children(self):
        before = set(mp.active_children())
        for timeout, error, message in [(60, RuntimeError, "bad demo"), (0, TimeoutError, "timed out")]:
            with patch.object(rollout_parallel, "_worker", _fake_worker), patch.object(rollout_parallel, "_TIMEOUT_SECONDS", timeout):
                with self.assertRaisesRegex(error, message):
                    rollout_parallel.evaluate_parallel(policy={"device": "cpu"}, jobs=[_job(-1)],
                                                   settings=_SETTINGS, width=4, batch_size=1)
            self.assertFalse(set(mp.active_children()) - before)

    def test_sticky_task_routing_pins_workers_and_handles_overflow(self):
        """Sticky routing pins each worker to one task when width >= tasks and drains overflow when width < tasks."""
        def make_jobs(task_names, per_task):
            jobs = []
            for task_index, task in enumerate(task_names):
                for state_index in range(per_task):
                    jobs.append({
                        "task": task,
                        "episode": str(state_index),
                        "demo_file": f"{task}.h5",
                        "repeat": 0,
                        "env_seed": 100 + task_index * 10 + state_index,
                        "policy_seed": 200 + task_index * 10 + state_index,
                    })
            return jobs

        # Case 1: width=4 >= 2 tasks -> each slot stays strictly pinned to one task.
        jobs = make_jobs(["task_a", "task_b"], 3)
        slots = [Mock() for _ in range(4)]
        for slot in slots:
            sent = []
            slot.sent_jobs = sent

            def make_send(record):
                def send(item):
                    if isinstance(item, dict):
                        record.append(item)
                return send

            slot.send.side_effect = make_send(sent)
            slot.recv.side_effect = [("inputs", 0), ("done", (True, 1, "success"))] * 4

        with (
            patch.object(rollout_parallel, "_workers", return_value=nullcontext(slots)),
            patch.object(
                rollout_parallel,
                "_predict",
                side_effect=lambda *, policy, batch, action_steps, num_action_steps: np.zeros(
                    (len(batch), action_steps, 1), dtype=np.float32
                ),
            ),
        ):
            results = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=jobs,
                settings=_SETTINGS,
                width=4,
                batch_size=4,
                sticky_task_routing=True,
            )

        self.assertEqual([r["task"] for r in results], [j["task"] for j in jobs])
        for slot in slots:
            tasks_seen = {job["task"] for job in slot.sent_jobs}
            self.assertEqual(len(tasks_seen), 1)

        # Case 2: width=2 < 4 tasks -> overflow tasks are still completed without starvation.
        overflow_jobs = make_jobs(["t0", "t1", "t2", "t3"], 2)
        small_slots = [Mock() for _ in range(2)]
        for slot in small_slots:
            slot.recv.side_effect = [("inputs", 0), ("done", (True, 1, "success"))] * 6

        with (
            patch.object(rollout_parallel, "_workers", return_value=nullcontext(small_slots)),
            patch.object(
                rollout_parallel,
                "_predict",
                side_effect=lambda *, policy, batch, action_steps, num_action_steps: np.zeros(
                    (len(batch), action_steps, 1), dtype=np.float32
                ),
            ),
        ):
            overflow_results = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=overflow_jobs,
                settings=_SETTINGS,
                width=2,
                batch_size=2,
                sticky_task_routing=True,
            )

        self.assertEqual(len(overflow_results), 8)
        self.assertEqual([r["task"] for r in overflow_results], [j["task"] for j in overflow_jobs])
        self.assertTrue(all(r["success"] for r in overflow_results))

    def test_benchmark_env_pool_soft_reset_gripper_fixtures_and_eviction(self):
        """BenchmarkEnvPool reuses one env per task with soft reset, cleared gripper, canonical fixtures, and single-env eviction."""
        import sys
        from types import ModuleType
        from pathlib import Path
        from nano_pi0 import rollout

        created = []

        class FakeGripper:
            def __init__(self):
                self.dof = 1
                self.current_action = np.zeros(self.dof)

        class FakeRobot:
            def __init__(self):
                self.gripper = FakeGripper()

        class FakeModel:
            def __init__(self):
                self.body_pos = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
                self.body_quat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

        class FakeData:
            def __init__(self):
                self.qacc_warmstart = np.array([9.0, -4.0], dtype=np.float64)

        class FakeSim:
            def __init__(self):
                self.model = FakeModel()
                self.data = FakeData()
                self.forward_calls = 0

            def forward(self):
                self.forward_calls += 1

        class FakeEnv:
            def __init__(self):
                self.hard_reset = True
                self.robots = [FakeRobot()]
                self.sim = FakeSim()

        class FakeWrapper:
            def __init__(self, *, bddl_file_name):
                self.bddl = bddl_file_name
                self.env = FakeEnv()
                self.reset_hard_flags = []
                self.closed = False
                self.set_states = []
                self.step_calls = 0
                created.append(self)

            def reset(self):
                self.reset_hard_flags.append(self.env.hard_reset)
                if self.env.hard_reset:
                    # Sample fixture pose from numpy RNG to verify canonical seeding.
                    self.env.sim.model.body_pos[:] = np.random.rand(1, 3)

            def get_sim_state(self):
                return np.zeros(4, dtype=np.float64)

            def set_init_state(self, state):
                self.set_states.append(state.copy())

            def step(self, action):
                self.step_calls += 1
                return {"step": self.step_calls}, 0.0, False, {}

            def close(self):
                self.closed = True

        fake_benchmark = ModuleType("libero.libero.benchmark")
        fake_benchmark.task_maps = {
            "suite": {
                "task_a": type("Task", (), {"language": "do a"})(),
                "task_b": type("Task", (), {"language": "do b"})(),
            }
        }
        fake_envs = ModuleType("libero.libero.envs")
        fake_envs.OffScreenRenderEnv = FakeWrapper
        fake_libero = ModuleType("libero")
        fake_libero_sub = ModuleType("libero.libero")

        def fake_benchmark_task(*, demo_file, libero_root):
            stem = Path(demo_file).stem
            return Path(f"/fake/suite/{stem}.bddl"), [np.full(4, float(i)) for i in range(10)]

        modules = {
            "libero": fake_libero,
            "libero.libero": fake_libero_sub,
            "libero.libero.benchmark": fake_benchmark,
            "libero.libero.envs": fake_envs,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(rollout, "_libero_config", return_value=nullcontext(Path("/fake"))),
            patch.object(rollout, "benchmark_task", side_effect=fake_benchmark_task),
        ):
            pool = rollout.BenchmarkEnvPool()
            # 1. Cold open on task_a: hard reset with canonical seed, leaving caller RNG intact.
            np.random.seed(12345)
            expected_next = np.random.RandomState(12345).rand()
            env1, inst1, _ = pool.open(demo_file=Path("task_a.hdf5"), state_index=0)
            self.assertEqual(np.random.rand(), expected_next)
            self.assertEqual(inst1, "do a")
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].reset_hard_flags, [True])
            self.assertTrue(np.all(env1.sim.data.qacc_warmstart == 0.0))
            canonical_pos = env1.sim.model.body_pos.copy()

            # Dirty gripper, fixtures, and warmstart before warm reuse.
            env1.robots[0].gripper.current_action = np.array([1.0, -1.0])
            env1.sim.model.body_pos[:] = -99.0
            env1.sim.data.qacc_warmstart[:] = 5.0

            # 2. Warm open on task_a: reuses wrapper, soft-resets, clears gripper & warmstart, restores fixtures.
            env2, inst2, _ = pool.open(demo_file=Path("task_a.hdf5"), state_index=3)
            self.assertIs(env2, env1)
            self.assertEqual(inst2, "do a")
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].reset_hard_flags, [True, False])
            self.assertTrue(env2.hard_reset)
            self.assertEqual(env2.robots[0].gripper.current_action.shape, (1,))
            self.assertEqual(env2.robots[0].gripper.current_action[0], 0.0)
            np.testing.assert_array_equal(env2.sim.model.body_pos, canonical_pos)
            self.assertTrue(np.all(env2.sim.data.qacc_warmstart == 0.0))

            # 3. Switching to task_b closes task_a's wrapper first (bounds VRAM at 1 env/worker).
            _, inst3, _ = pool.open(demo_file=Path("task_b.hdf5"), state_index=1)
            self.assertEqual(inst3, "do b")
            self.assertTrue(created[0].closed)
            self.assertEqual(len(created), 2)
            self.assertFalse(created[1].closed)

            pool.close()
            self.assertTrue(created[1].closed)

    def test_shared_memory_matches_pipe_and_cleans_segments(self):
        """Verify shared-memory IPC produces identical results to pipes without leaking /dev/shm."""
        jobs = [_job(i) for i in range(5)]
        seen_names = []
        original_read = rollout_parallel._SharedObservationReader.read

        def record_read(reader, *, payload):
            seen_names.append(payload["shm_name"])
            return original_read(reader, payload=payload)

        def predict(*, policy, instructions, robot_states, cam_obs, generators, num_action_steps):
            actions = robot_states[:, :1] + torch.arange(50)
            actions[:, 10:] = -1
            return actions.unsqueeze(-1)

        with (
            patch.object(rollout_parallel, "_worker", _fake_worker),
            patch.object(batch_inference, "predict_batch", predict),
            patch.object(rollout_parallel._SharedObservationReader, "read", record_read),
        ):
            pipe_results = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=jobs,
                settings=_SETTINGS,
                width=4,
                batch_size=4,
                use_shared_memory=False,
            )
            shm_results = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=jobs,
                settings=_SETTINGS,
                width=4,
                batch_size=4,
                use_shared_memory=True,
            )

        self.assertEqual(shm_results, pipe_results)
        self.assertTrue(seen_names)
        for name in set(seen_names):
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)

    def test_rollout_pool_reuses_workers_across_evaluations(self):
        """Verify one RolloutPool serves multiple evaluations using the exact same child PIDs."""
        jobs = [_job(i) for i in range(4)]
        seen_pids = [[], []]
        call_index = 0

        def predict(*, policy, instructions, robot_states, cam_obs, generators, num_action_steps):
            for text in instructions:
                _, pid = text.split(":")
                seen_pids[call_index].append(int(pid))
            actions = robot_states[:, :1] + torch.arange(50)
            actions[:, 10:] = -1
            return actions.unsqueeze(-1)

        with (
            patch.object(rollout_parallel, "_worker", _pid_worker),
            patch.object(batch_inference, "predict_batch", predict),
            rollout_parallel.RolloutPool(width=2, settings=_SETTINGS, use_shared_memory=True) as pool,
        ):
            first = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=jobs,
                settings=_SETTINGS,
                width=2,
                batch_size=2,
                pool=pool,
            )
            call_index = 1
            second = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=jobs,
                settings=_SETTINGS,
                width=2,
                batch_size=2,
                pool=pool,
            )

        self.assertEqual(first, second)
        self.assertEqual(len(set(seen_pids[0])), 2)
        self.assertEqual(set(seen_pids[0]), set(seen_pids[1]))

    def test_rollout_pool_blocks_reuse_after_error_and_reaps_children(self):
        """A worker error marks the pool broken and teardown reaps all child processes."""
        before = set(mp.active_children())
        with patch.object(rollout_parallel, "_worker", _fake_worker):
            with rollout_parallel.RolloutPool(width=2, settings=_SETTINGS, use_shared_memory=True) as pool:
                with self.assertRaisesRegex(RuntimeError, "bad demo"):
                    rollout_parallel.evaluate_parallel(
                        policy={"device": "cpu"},
                        jobs=[_job(-1)],
                        settings=_SETTINGS,
                        width=2,
                        batch_size=1,
                        pool=pool,
                    )
                with self.assertRaisesRegex(RuntimeError, "cannot be reused"):
                    rollout_parallel.evaluate_parallel(
                        policy={"device": "cpu"},
                        jobs=[_job(0)],
                        settings=_SETTINGS,
                        width=2,
                        batch_size=1,
                        pool=pool,
                    )
        self.assertFalse(set(mp.active_children()) - before)

    def test_sticky_task_routing_pins_workers_and_handles_overflow(self):
        """Sticky routing pins each worker to one task when width >= tasks and drains overflow when width < tasks."""
        def make_jobs(task_names, per_task):
            jobs = []
            for task_index, task in enumerate(task_names):
                for state_index in range(per_task):
                    jobs.append({
                        "task": task,
                        "episode": str(state_index),
                        "demo_file": f"{task}.h5",
                        "repeat": 0,
                        "env_seed": 100 + task_index * 10 + state_index,
                        "policy_seed": 200 + task_index * 10 + state_index,
                    })
            return jobs

        # Case 1: width=4 >= 2 tasks -> each slot stays strictly pinned to one task.
        jobs = make_jobs(["task_a", "task_b"], 3)
        slots = [Mock() for _ in range(4)]
        for slot in slots:
            sent = []
            slot.sent_jobs = sent

            def make_send(record):
                def send(item):
                    if isinstance(item, dict):
                        record.append(item)
                return send

            slot.send.side_effect = make_send(sent)
            slot.recv.side_effect = [("inputs", 0), ("done", (True, 1, "success"))] * 4

        with (
            patch.object(rollout_parallel, "_workers", return_value=nullcontext(slots)),
            patch.object(
                rollout_parallel,
                "_predict",
                side_effect=lambda *, policy, batch, action_steps, num_action_steps: np.zeros(
                    (len(batch), action_steps, 1), dtype=np.float32
                ),
            ),
        ):
            results = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=jobs,
                settings=_SETTINGS,
                width=4,
                batch_size=4,
                sticky_task_routing=True,
            )

        self.assertEqual([r["task"] for r in results], [j["task"] for j in jobs])
        for slot in slots:
            tasks_seen = {job["task"] for job in slot.sent_jobs}
            self.assertEqual(len(tasks_seen), 1)

        # Case 2: width=2 < 4 tasks -> overflow tasks are still completed without starvation.
        overflow_jobs = make_jobs(["t0", "t1", "t2", "t3"], 2)
        small_slots = [Mock() for _ in range(2)]
        for slot in small_slots:
            slot.recv.side_effect = [("inputs", 0), ("done", (True, 1, "success"))] * 6

        with (
            patch.object(rollout_parallel, "_workers", return_value=nullcontext(small_slots)),
            patch.object(
                rollout_parallel,
                "_predict",
                side_effect=lambda *, policy, batch, action_steps, num_action_steps: np.zeros(
                    (len(batch), action_steps, 1), dtype=np.float32
                ),
            ),
        ):
            overflow_results = rollout_parallel.evaluate_parallel(
                policy={"device": "cpu"},
                jobs=overflow_jobs,
                settings=_SETTINGS,
                width=2,
                batch_size=2,
                sticky_task_routing=True,
            )

        self.assertEqual(len(overflow_results), 8)
        self.assertEqual([r["task"] for r in overflow_results], [j["task"] for j in overflow_jobs])
        self.assertTrue(all(r["success"] for r in overflow_results))

    def test_benchmark_env_pool_soft_reset_gripper_fixtures_and_eviction(self):
        """BenchmarkEnvPool reuses one env per task with soft reset, cleared gripper, canonical fixtures, and single-env eviction."""
        import sys
        from types import ModuleType
        from pathlib import Path
        from nano_pi0 import rollout

        created = []

        class FakeGripper:
            def __init__(self):
                self.dof = 1
                self.current_action = np.zeros(self.dof)

        class FakeRobot:
            def __init__(self):
                self.gripper = FakeGripper()

        class FakeModel:
            def __init__(self):
                self.body_pos = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
                self.body_quat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

        class FakeData:
            def __init__(self):
                self.qacc_warmstart = np.array([9.0, -4.0], dtype=np.float64)

        class FakeSim:
            def __init__(self):
                self.model = FakeModel()
                self.data = FakeData()
                self.forward_calls = 0

            def forward(self):
                self.forward_calls += 1

        class FakeEnv:
            def __init__(self):
                self.hard_reset = True
                self.robots = [FakeRobot()]
                self.sim = FakeSim()

        class FakeWrapper:
            def __init__(self, *, bddl_file_name):
                self.bddl = bddl_file_name
                self.env = FakeEnv()
                self.reset_hard_flags = []
                self.closed = False
                self.set_states = []
                self.step_calls = 0
                created.append(self)

            def reset(self):
                self.reset_hard_flags.append(self.env.hard_reset)
                if self.env.hard_reset:
                    # Sample fixture pose from numpy RNG to verify canonical seeding.
                    self.env.sim.model.body_pos[:] = np.random.rand(1, 3)

            def get_sim_state(self):
                return np.zeros(4, dtype=np.float64)

            def set_init_state(self, state):
                self.set_states.append(state.copy())

            def step(self, action):
                self.step_calls += 1
                return {"step": self.step_calls}, 0.0, False, {}

            def close(self):
                self.closed = True

        fake_benchmark = ModuleType("libero.libero.benchmark")
        fake_benchmark.task_maps = {
            "suite": {
                "task_a": type("Task", (), {"language": "do a"})(),
                "task_b": type("Task", (), {"language": "do b"})(),
            }
        }
        fake_envs = ModuleType("libero.libero.envs")
        fake_envs.OffScreenRenderEnv = FakeWrapper
        fake_libero = ModuleType("libero")
        fake_libero_sub = ModuleType("libero.libero")

        def fake_benchmark_task(*, demo_file, libero_root):
            stem = Path(demo_file).stem
            return Path(f"/fake/suite/{stem}.bddl"), [np.full(4, float(i)) for i in range(10)]

        modules = {
            "libero": fake_libero,
            "libero.libero": fake_libero_sub,
            "libero.libero.benchmark": fake_benchmark,
            "libero.libero.envs": fake_envs,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(rollout, "_libero_config", return_value=nullcontext(Path("/fake"))),
            patch.object(rollout, "benchmark_task", side_effect=fake_benchmark_task),
        ):
            pool = rollout.BenchmarkEnvPool()
            # 1. Cold open on task_a: hard reset with canonical seed, leaving caller RNG intact.
            np.random.seed(12345)
            expected_next = np.random.RandomState(12345).rand()
            env1, inst1, _ = pool.open(demo_file=Path("task_a.hdf5"), state_index=0)
            self.assertEqual(np.random.rand(), expected_next)
            self.assertEqual(inst1, "do a")
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].reset_hard_flags, [True])
            self.assertTrue(np.all(env1.sim.data.qacc_warmstart == 0.0))
            canonical_pos = env1.sim.model.body_pos.copy()

            # Dirty gripper, fixtures, and warmstart before warm reuse.
            env1.robots[0].gripper.current_action = np.array([1.0, -1.0])
            env1.sim.model.body_pos[:] = -99.0
            env1.sim.data.qacc_warmstart[:] = 5.0

            # 2. Warm open on task_a: reuses wrapper, soft-resets, clears gripper & warmstart, restores fixtures.
            env2, inst2, _ = pool.open(demo_file=Path("task_a.hdf5"), state_index=3)
            self.assertIs(env2, env1)
            self.assertEqual(inst2, "do a")
            self.assertEqual(len(created), 1)
            self.assertEqual(created[0].reset_hard_flags, [True, False])
            self.assertTrue(env2.hard_reset)
            self.assertEqual(env2.robots[0].gripper.current_action.shape, (1,))
            self.assertEqual(env2.robots[0].gripper.current_action[0], 0.0)
            np.testing.assert_array_equal(env2.sim.model.body_pos, canonical_pos)
            self.assertTrue(np.all(env2.sim.data.qacc_warmstart == 0.0))

            # 3. Switching to task_b closes task_a's wrapper first (bounds VRAM at 1 env/worker).
            _, inst3, _ = pool.open(demo_file=Path("task_b.hdf5"), state_index=1)
            self.assertEqual(inst3, "do b")
            self.assertTrue(created[0].closed)
            self.assertEqual(len(created), 2)
            self.assertFalse(created[1].closed)

            pool.close()
            self.assertTrue(created[1].closed)
