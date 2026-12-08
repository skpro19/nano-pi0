# Nano π₀

This project starts by checking that a recorded LIBERO-Spatial demo succeeds when its actions are replayed in the simulator. The check runs headlessly; no GPU or model weights are needed.

## Setup

On a fresh checkout, run from the project root:

```sh
uv sync --locked
mkdir -p third_party
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
```

`uv` manages the Python 3.12 `.venv`. The replay script imports LIBERO from the pinned checkout so its task definitions and assets are available; no separate `pip install` is needed.

Place the [official LIBERO-Spatial HDF5 demonstrations](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets) in `datasets/libero_spatial/`. The local dataset and LIBERO checkout are ignored by Git, so a fresh checkout needs both setup steps. No sibling project is required.

For interactive data exploration, see [Notebooks](notebooks/README.md). JupyterLab is optional.

## Replay one demonstration

```sh
uv run --locked scripts/replay_libero_demo.py
```

To watch the same replay in a live MuJoCo window (requires a desktop display):

```sh
uv run --locked scripts/replay_libero_demo.py --viewer
```

The viewer plays at the recorded control rate, holds the final frame for two seconds, then closes automatically.

To record the simulator’s agent-view camera (requires `ffmpeg` and a working MuJoCo rendering backend):

```sh
uv run --locked scripts/replay_libero_demo.py --video outputs/libero_spatial_demo_0.mp4
```

By default, this replays `demo_0` of the task that moves the bowl from between the plate and ramekin onto the plate. To replay a different demo, pass its HDF5 path and `--episode demo_N`. The script restores the initial state once, then steps through the raw actions. It prints `PASS` and the first successful action, or returns a nonzero exit status.
