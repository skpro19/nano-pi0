"""Read the official evaluation starts from the pinned LIBERO checkout."""

from pathlib import Path

import h5py
import numpy as np
import torch

from nano_pi0.constants import BENCHMARK_STATES
from nano_pi0.libero_demo import task_spec


def benchmark_task(*, demo_file: Path, libero_root: Path):
    """Resolve the task from dataset metadata, without restoring a demonstration."""
    with h5py.File(demo_file, "r") as file:
        _, kwargs = task_spec(file["data"], libero_root)
    bddl = Path(kwargs["bddl_file_name"])
    if demo_file.name != f"{bddl.stem}_demo.hdf5":
        raise ValueError(f"Task mismatch between {demo_file} and {bddl}")
    relative = bddl.relative_to((libero_root / "bddl_files").resolve())
    path = libero_root / "init_files" / relative.with_suffix(".pruned_init")
    return bddl, load_initial_states(path)


def load_initial_states(path: Path) -> np.ndarray:
    """Allow only the NumPy types needed by LIBERO's torch-serialized state matrices."""
    # The pinned files predate NumPy's rename of numpy.core to numpy._core.
    allowed = [
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(allowed):
        states = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(states, np.ndarray) or states.ndim != 2
            or states.shape[0] != BENCHMARK_STATES or not states.shape[1]
            or not np.isfinite(states).all()):
        raise ValueError(f"Expected {BENCHMARK_STATES} finite LIBERO initial states in {path}")
    return states


def verify_initial_states(*, task_files, libero_checkout: Path):
    """Fail provisioning before training if a configured task lacks usable starts."""
    root = libero_checkout.resolve() / "libero" / "libero"
    for task, demo_file in task_files.items():
        bddl, states = benchmark_task(demo_file=demo_file, libero_root=root)
        if bddl.stem != task or len(np.unique(states, axis=0)) != BENCHMARK_STATES:
            raise ValueError(f"Mismatched task or duplicate LIBERO initial states for {task}")
