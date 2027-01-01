"""Restore and run a single closed-loop LIBERO policy episode."""

from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np
import torch

from nano_pi0.constants import BENCHMARK_STATES
from nano_pi0.libero_demo import DEFAULT_DEMO, resolve_model_assets, task_spec, text
from nano_pi0.libero_states import benchmark_task

DEFAULT_LIBERO_CHECKOUT = Path(__file__).resolve().parents[1] / "third_party" / "LIBERO"
REQUIRED_CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")


@contextmanager
def _libero_config(*, demo_file, libero_checkout):
    """Keep both benchmark and demonstration environments isolated from ~/.libero."""
    demo_file = Path(demo_file).resolve()
    libero_checkout = Path(libero_checkout).resolve()
    libero_root = libero_checkout / "libero" / "libero"
    if not (libero_root / "assets").is_dir():
        raise ValueError(f"LIBERO assets not found in {libero_root}; see README.md for checkout instructions")
    paths = {
        "benchmark_root": str(libero_root),
        "assets": str(libero_root / "assets"),
        "bddl_files": str(libero_root / "bddl_files"),
        "init_states": str(libero_root / "init_files"),
        "datasets": str(demo_file.parent),
    }
    # LIBERO reads its config on import. Keep rollout independent of ~/.libero.
    with TemporaryDirectory(prefix="nano-pi0-rollout-") as directory:
        (Path(directory) / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
        previous_config = os.environ.get("LIBERO_CONFIG_PATH")
        os.environ["LIBERO_CONFIG_PATH"] = directory
        sys.path.insert(0, str(libero_checkout))
        try:
            yield libero_root
        finally:
            sys.path.pop(0)
            if previous_config is None:
                del os.environ["LIBERO_CONFIG_PATH"]
            else:
                os.environ["LIBERO_CONFIG_PATH"] = previous_config


def _canonical_fixture_seed(*, bddl_name: str) -> int:
    """Derive a deterministic 32-bit seed for one task's canonical static fixture pose."""
    return int.from_bytes(hashlib.sha256(bddl_name.encode("utf-8")).digest()[:4], "big")


def _settle_benchmark_state(*, wrapper, state):
    """Set the flattened benchmark state and settle with an open gripper before policy step 1."""
    if state.shape != wrapper.get_sim_state().shape:
        raise ValueError("Benchmark initial state does not match the simulator state")
    wrapper.set_init_state(state)
    for _ in range(10):
        observation, _, _, _ = wrapper.step([0, 0, 0, 0, 0, 0, -1])
    return observation


def _restore_benchmark_state(*, wrapper, state):
    """Restore the official start and settle with an open gripper before policy step 1."""
    wrapper.reset()
    return _settle_benchmark_state(wrapper=wrapper, state=state)


class BenchmarkEnvPool:
    """Cache at most one headless LIBERO environment per worker and soft-reset between trials."""

    def __init__(self, *, libero_checkout: Path = DEFAULT_LIBERO_CHECKOUT):
        self._libero_checkout = Path(libero_checkout).resolve()
        self._resident = None
        self._tasks = {}

    def open(self, *, demo_file: Path, state_index: int):
        """Return (env, instruction, observation) using a cached soft-reset env when possible."""
        if type(state_index) is not int or not 0 <= state_index < BENCHMARK_STATES:
            raise ValueError(f"Expected a benchmark state index from 0 to {BENCHMARK_STATES - 1}")
        demo_key = str(Path(demo_file).resolve())
        with _libero_config(demo_file=demo_file, libero_checkout=self._libero_checkout) as root:
            from libero.libero.benchmark import task_maps
            from libero.libero.envs import OffScreenRenderEnv

            if demo_key not in self._tasks:
                bddl, states = benchmark_task(demo_file=Path(demo_file), libero_root=root)
                instruction = task_maps[bddl.parent.name][bddl.stem].language
                self._tasks[demo_key] = (str(bddl), bddl.name, states, instruction)
            bddl_str, bddl_name, states, instruction = self._tasks[demo_key]

            if self._resident is not None and self._resident["bddl"] != bddl_str:
                # Bound worker VRAM at one live simulator across task switches.
                self.close()

            if self._resident is None:
                # Seed model build from bddl_name so every worker shares the same canonical fixtures.
                python_rng = random.getstate()
                numpy_rng = np.random.get_state()
                canonical_seed = _canonical_fixture_seed(bddl_name=bddl_name)
                try:
                    random.seed(canonical_seed)
                    np.random.seed(canonical_seed)
                    wrapper = OffScreenRenderEnv(bddl_file_name=bddl_str)
                    wrapper.reset()
                finally:
                    random.setstate(python_rng)
                    np.random.set_state(numpy_rng)
                body_pos = wrapper.env.sim.model.body_pos.copy()
                body_quat = wrapper.env.sim.model.body_quat.copy()
                self._resident = {
                    "bddl": bddl_str,
                    "wrapper": wrapper,
                    "body_pos": body_pos,
                    "body_quat": body_quat,
                }
            else:
                wrapper = self._resident["wrapper"]
                prev_hard_reset = wrapper.env.hard_reset
                wrapper.env.hard_reset = False
                try:
                    wrapper.reset()
                finally:
                    wrapper.env.hard_reset = prev_hard_reset
                # Clear stateful gripper command and restore canonical fixture poses.
                for robot in wrapper.env.robots:
                    robot.gripper.current_action = np.zeros(robot.gripper.dof)
                wrapper.env.sim.model.body_pos[:] = self._resident["body_pos"]
                wrapper.env.sim.model.body_quat[:] = self._resident["body_quat"]

            wrapper.env.sim.data.qacc_warmstart[:] = 0.0
            wrapper.env.sim.forward()
            observation = _settle_benchmark_state(wrapper=wrapper, state=states[state_index])
            return wrapper.env, instruction, observation

    def close(self):
        """Close the resident simulator owned by this worker."""
        if self._resident is None:
            return
        wrapper = self._resident["wrapper"]
        self._resident = None
        wrapper.close()


@contextmanager
def open_benchmark_episode(
    *,
    demo_file: Path,
    state_index: int,
    libero_checkout: Path = DEFAULT_LIBERO_CHECKOUT):
    """Start an official headless episode using the benchmark's BDDL, not a demo XML."""
    if type(state_index) is not int or not 0 <= state_index < BENCHMARK_STATES:
        raise ValueError(f"Expected a benchmark state index from 0 to {BENCHMARK_STATES - 1}")
    with _libero_config(demo_file=demo_file, libero_checkout=libero_checkout) as root:
        from libero.libero.benchmark import task_maps
        from libero.libero.envs import OffScreenRenderEnv

        bddl, states = benchmark_task(demo_file=Path(demo_file), libero_root=root)
        # LIBERO's benchmark prompt matches training, unlike the BDDL's internal wording.
        instruction = task_maps[bddl.parent.name][bddl.stem].language
        wrapper = OffScreenRenderEnv(bddl_file_name=str(bddl))
        try:
            observation = _restore_benchmark_state(wrapper=wrapper, state=states[state_index])
            # The policy loop uses robosuite's action_dim and LIBERO's _check_success.
            yield wrapper.env, instruction, observation
        finally:
            wrapper.close()


@contextmanager
def open_episode(
    *,
    demo_file: Path = DEFAULT_DEMO,
    episode_name: str = "demo_0",
    libero_checkout: Path = DEFAULT_LIBERO_CHECKOUT):
    """Restore one recorded LIBERO state and yield the env, instruction and observation."""
    import robosuite

    with _libero_config(demo_file=demo_file, libero_checkout=libero_checkout) as libero_root:
        env = None
        try:
            from libero.libero.envs import TASK_MAPPING

            with h5py.File(demo_file, "r") as file:
                data = file["data"]
                problem, kwargs = task_spec(data, libero_root, render_video=True)
                # Replay disables camera observations; rollout needs both views live.
                kwargs.update(
                    use_camera_obs=True,
                    camera_names=list(REQUIRED_CAMERA_NAMES),
                )
                instruction = json.loads(text(data.attrs["problem_info"]))["language_instruction"]
                episode = data[episode_name]
                actions, states = episode["actions"], episode["states"]
                if actions.ndim != 2 or states.ndim != 2 or not len(actions) or not len(states):
                    raise ValueError("Expected nonempty [steps, dimensions] actions and states")

                env = TASK_MAPPING[problem](**kwargs)
                if actions.shape[1] != env.action_dim:
                    raise ValueError(
                        f"Action width {actions.shape[1]} != environment width {env.action_dim}"
                    )
                xml = resolve_model_assets(
                    episode.attrs["model_file"],
                    libero_root,
                    Path(robosuite.__file__).resolve().parent,
                )
                env.reset()
                env.reset_from_xml_string(xml)
                env.sim.reset()
                state = states[0]
                if state.shape != env.sim.get_state().flatten().shape or not np.isfinite(state).all():
                    raise ValueError("Recorded initial state does not match the simulator state")
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                # Render the camera observables from the restored state without stepping.
                observation = env._get_observations(force_update=True)
                for camera_name in REQUIRED_CAMERA_NAMES:
                    image = observation.get(f"{camera_name}_image")
                    if image is None or image.ndim != 3 or image.shape[2] != 3:
                        raise ValueError(f"Camera {camera_name} did not return an RGB image")
                yield env, instruction, observation
        finally:
            if env is not None:
                env.close()


def predict_action_chunk(**kwargs):
    """Keep the VLM stack out of spawned simulator-only processes."""
    from nano_pi0.inference import predict_action_chunk as predict
    return predict(**kwargs)


def prepare_inputs(*, obs: dict[str, Any], instruction: str):
    """Batch the live state and camera views in the policy's training order."""
    state = np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
    robot_states = torch.from_numpy(state).float().unsqueeze(0)
    cam_obs = tuple(torch.from_numpy(obs[f"{name}_image"]).unsqueeze(0) for name in REQUIRED_CAMERA_NAMES)
    return [instruction], cam_obs, robot_states


def run_episode(
    *,
    env: Any,
    obs: dict[str, Any],
    instruction: str,
    policy: dict[str, Any],
    num_action_steps: int,
    execute_action_steps: int = 10,
    max_env_steps: int = 300,
    viewer: Any = None):
    """Run receding-horizon control and return success, steps and exit reason."""
    chunk_size = policy["model"].action_chunk_size
    if not 1 <= execute_action_steps <= chunk_size:
        raise ValueError(f"execute_action_steps must be between 1 and {chunk_size}")

    step = 0
    while step < max_env_steps:
        if viewer is not None and not viewer.is_running():
            return False, step, "viewer_closed"

        # Keep policy inference outside the viewer lock so the window stays responsive.
        instructions, cam_obs, robot_states = prepare_inputs(obs=obs, instruction=instruction)
        pred_actions = predict_action_chunk(
            policy=policy,
            instructions=instructions,
            robot_states=robot_states,
            cam_obs=cam_obs,
            num_action_steps=num_action_steps,
        )

        if not torch.isfinite(pred_actions).all():
            raise ValueError("Predicted actions are not valid")

        # Replan from the fresh observation after executing this prefix.
        pred_actions_np = pred_actions.detach().cpu().numpy().squeeze(0)

        for k in range(execute_action_steps):
            action = pred_actions_np[k, :]
            if action.shape[0] != env.action_dim:
                raise ValueError(f"Action width {action.shape[0]} != environment width {env.action_dim}")
            if viewer is not None and not viewer.is_running():
                return False, step, "viewer_closed"

            lock = viewer.lock() if viewer is not None else nullcontext()
            with lock:
                obs, _, _, _ = env.step(action)
                success = env._check_success()
            step += 1
            if viewer is not None:
                viewer.sync()

            if success:
                return True, step, "success"
            if step >= max_env_steps:
                break

    return False, step, "step_limit"
