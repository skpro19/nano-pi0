"""Restore and run a single closed-loop LIBERO policy episode."""

from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np
import torch

from nano_pi0.libero_demo import DEFAULT_DEMO, resolve_model_assets, task_spec, text

DEFAULT_LIBERO_CHECKOUT = Path(__file__).resolve().parents[1] / "third_party" / "LIBERO"
REQUIRED_CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")


@contextmanager
def open_episode(
    *,
    demo_file: Path = DEFAULT_DEMO,
    episode_name: str = "demo_0",
    libero_checkout: Path = DEFAULT_LIBERO_CHECKOUT):
    """Restore one recorded LIBERO state and yield the env, instruction and observation."""
    import robosuite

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
            sys.path.pop(0)
            if previous_config is None:
                del os.environ["LIBERO_CONFIG_PATH"]
            else:
                os.environ["LIBERO_CONFIG_PATH"] = previous_config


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
            cam_obs=cam_obs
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
