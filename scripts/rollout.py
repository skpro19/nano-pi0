#!/usr/bin/env python3
"""Run one closed-loop LIBERO episode with the trained Nano Pi 0 policy."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import robosuite
from typing import Any
import torch    

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.replay_libero_demo import (
    DEFAULT_DEMO,
    live_viewer,
    resolve_model_assets,
    task_spec,
    text,
)

from nano_pi0.constants import ACTION_CHUNK_SIZE
from nano_pi0.inference import load_policy, predict_action_chunk

DEFAULT_LIBERO_CHECKOUT = PROJECT_ROOT / "third_party" / "LIBERO"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "checkpoints" / "2026-12-24_02-43-48-533841" / "best.pt"
REQUIRED_CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")


@contextmanager
def open_episode(
    *,
    demo_file: Path = DEFAULT_DEMO,
    episode_name: str = "demo_0",
    libero_checkout: Path = DEFAULT_LIBERO_CHECKOUT):
    """Restore one recorded LIBERO state and yield the env, instruction and observation."""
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


def prepare_inputs(
    *, 
    obs: dict[str, Any],
    instruction: str):
    """Prepare the inputs for the policy."""
    
    robot_states_np  = np.concatenate([obs["robot0_gripper_qpos"], obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
    robot_states     = torch.from_numpy(robot_states_np).to(torch.float32)[None, :]    
    cam_obs         = (torch.from_numpy(obs["agentview_image"])[None, :], torch.from_numpy(obs["robot0_eye_in_hand_image"])[None, :])

    return ([instruction], cam_obs, robot_states)


def run_episode(
    *, 
    env: Any, 
    obs: dict[str, Any], 
    instruction: str, 
    policy: dict[str, Any],
    execute_action_steps: int = 10, # receeding horizon control
    max_env_steps: int = 300,
    viewer: Any = None):
    """Run receding-horizon control and return success, steps and exit reason."""
    if execute_action_steps < 1 or execute_action_steps > ACTION_CHUNK_SIZE:
        raise ValueError(f"execute_action_steps must be between 1 and {ACTION_CHUNK_SIZE}")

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


def parse_args(*, argv: list[str] | None = None):
    """Parse command-line arguments for one rollout episode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="path to the trained checkpoint (defaults to the local best checkpoint)")
    parser.add_argument("--demo-file", type=Path, default=DEFAULT_DEMO,
                        help="original LIBERO task HDF5 file (defaults to the local smoke-test demo)")
    parser.add_argument("--episode", default="demo_0", help="HDF5 episode name (default: demo_0)")
    parser.add_argument("--execute-steps", type=int, default=10,
                        help="actions to execute per predicted chunk (default: 10)")
    parser.add_argument("--max-steps", type=int, default=300,
                        help="maximum simulator actions before timeout (default: 300)")
    parser.add_argument("--viewer", action="store_true", help="open a live MuJoCo window")
    parser.add_argument("--libero-checkout", type=Path, default=DEFAULT_LIBERO_CHECKOUT)
    return parser.parse_args(argv)


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    policy = load_policy(ckpt_path=args.checkpoint, device=torch.device("cuda"))
    with open_episode(
        demo_file=args.demo_file,
        episode_name=args.episode,
        libero_checkout=args.libero_checkout,
    ) as (env, instruction, observation):
        viewer_context = live_viewer(env) if args.viewer else nullcontext()
        with viewer_context as viewer:
            success, steps, exit_reason = run_episode(
                env=env,
                obs=observation,
                instruction=instruction,
                policy=policy,
                execute_action_steps=args.execute_steps,
                max_env_steps=args.max_steps,
                viewer=viewer,
            )
        print(f"exit reason: {exit_reason}, actions: {steps}")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())