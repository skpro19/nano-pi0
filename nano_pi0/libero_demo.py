"""Shared LIBERO demo metadata, asset resolution and visualization helpers."""

from contextlib import contextmanager
import json
import math
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEMO = (
    PROJECT_ROOT / "datasets" / "libero_spatial"
    / "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)


def text(value):
    """Decode HDF5 metadata stored as bytes or strings."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def task_spec(data, libero_root, render_video=False):
    """Resolve the recorded task and configure local offscreen rendering."""
    metadata = json.loads(text(data.attrs["env_args"]))
    recorded_path = text(data.attrs.get("bddl_file_name", metadata.get("bddl_file", "")))
    parts = recorded_path.replace("\\", "/").split("/")
    if "bddl_files" not in parts:
        raise ValueError("Demo metadata does not locate a task under bddl_files")
    base = (libero_root / "bddl_files").resolve()
    bddl = base.joinpath(*parts[parts.index("bddl_files") + 1:]).resolve()
    if not bddl.is_relative_to(base) or not bddl.is_file():
        raise ValueError(f"Task BDDL not found: {bddl}")
    kwargs = dict(metadata["env_kwargs"])
    kwargs.update(bddl_file_name=str(bddl), has_renderer=False,
                  has_offscreen_renderer=render_video, use_camera_obs=False,
                  ignore_done=True, hard_reset=False)
    return metadata["problem_name"], kwargs


def resolve_model_assets(xml, libero_root, robosuite_root):
    """Replace recorder-specific mesh and texture paths with local ones."""
    model = ET.fromstring(text(xml))
    for element in model.iter():
        filename = element.get("file")
        if not filename:
            continue
        parts = filename.replace("\\", "/").split("/")
        if "robosuite" in parts:
            boundary = len(parts) - 1 - parts[::-1].index("robosuite")
            asset = robosuite_root.joinpath(*parts[boundary + 1:])
        elif "assets" in parts:
            asset = libero_root.joinpath(*parts[parts.index("assets"):])
        else:
            asset = Path(filename)
        if not asset.is_file():
            raise ValueError(f"Model asset not found: {filename} (resolved to {asset})")
        element.set("file", str(asset.resolve()))
    return ET.tostring(model, encoding="unicode")


@contextmanager
def record_video(path, env):
    """Stream agent-view frames into an MP4 file."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("ffmpeg is required for --video")
    width, height = 640, 480
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", str(env.control_freq), "-i", "pipe:0",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        def capture():
            rgb = env.sim.render(width, height, camera_name="agentview")
            encoder.stdin.write(rgb[::-1].tobytes())

        yield capture
    if encoder.returncode:
        raise RuntimeError(f"ffmpeg exited with status {encoder.returncode}")
    print(f"Video saved to {path}")


def _overlay_anchor(*, model, camid):
    """Place a label anchor near the upper-left of the fixed agent-view frame."""
    import mujoco

    distance = 0.5
    half_height = distance * math.tan(math.radians(float(model.cam_fovy[camid]) / 2))
    half_width = half_height * 16 / 9
    local = np.array([-0.92 * half_width, 0.70 * half_height, -distance], dtype=np.float64)
    rotated = np.zeros(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(rotated, local, model.cam_quat[camid])
    return model.cam_pos[camid] + rotated


@contextmanager
def live_viewer(env, *, label=None):
    """Open a passive viewer using the agent-view camera with optional overlay text."""
    import mujoco
    import mujoco.viewer

    model, data = env.sim.model._model, env.sim.data._data
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            camid = env.sim.model.camera_name2id("agentview")
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = camid
            viewer.opt.geomgroup[0] = 0  # Hide collision geometry, as in the agent-view video.
            viewer.opt.geomgroup[1] = 1
            viewer.opt.label = mujoco.mjtLabel.mjLABEL_NONE
            if label is not None:
                # An invisible user-scene geom anchors readable text inside the viewer.
                scene = viewer.user_scn
                scene.ngeom = 1
                geom = scene.geoms[0]
                mujoco.mjv_initGeom(
                    geom,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([1e-6, 1e-6, 1e-6]),
                    _overlay_anchor(model=model, camid=camid),
                    np.eye(3).reshape(-1),
                    np.zeros(4, dtype=np.float32),
                )
                geom.label = str(label)[:99]
        viewer.sync()
        yield viewer
