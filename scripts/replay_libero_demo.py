#!/usr/bin/env python3
"""Replay one LIBERO demo headlessly or in a live MuJoCo window."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import robosuite

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.libero_demo import DEFAULT_DEMO, live_viewer, record_video, resolve_model_assets, task_spec


def replay(demo_file, episode_name, checkout, video=None, show_viewer=False):
    """Restore the demo state and replay the recorded actions in order."""
    libero_root = checkout / "libero" / "libero"
    if not (libero_root / "assets").is_dir():
        raise ValueError(f"LIBERO assets not found in {libero_root}; see README.md for checkout instructions")
    paths = {"benchmark_root": str(libero_root), "assets": str(libero_root / "assets"),
             "bddl_files": str(libero_root / "bddl_files"), "init_states": str(libero_root / "init_files"),
             "datasets": str(demo_file.parent)}
    # LIBERO reads config on import. Keep this script independent of ~/.libero.
    with TemporaryDirectory(prefix="nano-pi05-libero-") as directory:
        (Path(directory) / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
        previous_config = os.environ.get("LIBERO_CONFIG_PATH")
        os.environ["LIBERO_CONFIG_PATH"] = directory
        sys.path.insert(0, str(checkout))
        try:
            from libero.libero.envs import TASK_MAPPING

            with h5py.File(demo_file, "r") as file:
                data = file["data"]
                problem, kwargs = task_spec(data, libero_root, render_video=video is not None)
                episode = data[episode_name]
                actions, states = episode["actions"], episode["states"]
                if actions.ndim != 2 or states.ndim != 2 or not len(actions) or not len(states):
                    raise ValueError("Expected nonempty [steps, dimensions] actions and states")

                env = TASK_MAPPING[problem](**kwargs)
                try:
                    if actions.shape[1] != env.action_dim:
                        raise ValueError(f"Action width {actions.shape[1]} != environment width {env.action_dim}")
                    xml = resolve_model_assets(episode.attrs["model_file"], libero_root,
                                               Path(robosuite.__file__).resolve().parent)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.sim.reset()
                    state = states[0]
                    if state.shape != env.sim.get_state().flatten().shape or not np.isfinite(state).all():
                        raise ValueError("Recorded initial state does not match the simulator state")
                    env.sim.set_state_from_flattened(state)
                    env.sim.forward()
                    env._update_observables(force=True)
                    print(f"{demo_file.name}/{episode_name}: {len(actions)} actions, "
                          f"{env.action_dim} dimensions, {env.control_freq:g} Hz", flush=True)
                    first_success = None
                    video_context = record_video(video, env) if video else nullcontext()
                    viewer_context = live_viewer(env) if show_viewer else nullcontext()
                    with video_context as capture, viewer_context as viewer:
                        if capture:
                            capture()
                        if viewer is not None:
                            time.sleep(1)
                        start = time.monotonic()
                        for step, action in enumerate(actions, start=1):
                            if not np.isfinite(action).all():
                                raise ValueError(f"Non-finite action at step {step}")
                            if viewer is not None and not viewer.is_running():
                                print(f"Viewer closed after {step - 1}/{len(actions)} actions")
                                return False
                            with viewer.lock() if viewer is not None else nullcontext():
                                env.step(action)
                                if first_success is None and env._check_success():
                                    first_success = step
                            if capture:
                                capture()
                            if viewer is not None:
                                viewer.sync()
                                time.sleep(max(0, start + step / env.control_freq - time.monotonic()))
                        if first_success is None:
                            print(f"FAIL: no task success after {len(actions)} actions", flush=True)
                        else:
                            print(f"PASS: first task success at action {first_success}/{len(actions)}", flush=True)
                        if viewer is not None:
                            print("Replay finished. Closing the MuJoCo window in 2 seconds.", flush=True)
                            close_at = time.monotonic() + 2
                            while viewer.is_running() and time.monotonic() < close_at:
                                viewer.sync()
                                time.sleep(0.05)
                    return first_success is not None
                finally:
                    env.close()
        finally:
            sys.path.pop(0)
            if previous_config is None:
                del os.environ["LIBERO_CONFIG_PATH"]
            else:
                os.environ["LIBERO_CONFIG_PATH"] = previous_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo_file", type=Path, nargs="?", default=DEFAULT_DEMO,
                        help="original LIBERO task HDF5 file (defaults to the local smoke-test demo)")
    parser.add_argument("--episode", default="demo_0", help="HDF5 episode name (default: demo_0)")
    parser.add_argument("--libero-checkout", type=Path, default=PROJECT_ROOT / "third_party" / "LIBERO")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--video", type=Path, help="record agent-view camera to an MP4 (requires ffmpeg)")
    display.add_argument("--viewer", action="store_true", help="open a live MuJoCo window at the recorded control rate")
    args = parser.parse_args()
    if args.video and args.video.suffix.lower() != ".mp4":
        parser.error("--video must point to an .mp4 file")
    try:
        passed = replay(args.demo_file.resolve(), args.episode, args.libero_checkout.resolve(),
                        video=args.video, show_viewer=args.viewer)
        return 0 if passed else 1
    except (ValueError, KeyError, OSError, ImportError, RuntimeError, ET.ParseError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
