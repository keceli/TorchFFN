"""Explicit volume I/O; HDF5 dataset names are never inferred."""

from pathlib import Path
from types import ModuleType

import numpy as np
import torch


def _h5py() -> ModuleType:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("HDF5 support requires h5py; install torchffn[data]") from exc
    return h5py


def load_volume(
    path: str | Path, device: str | torch.device = "cpu", *, key: str = "volume"
) -> torch.Tensor:
    """Load a named HDF5 dataset or an NPY volume, preserving its dtype."""
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        with _h5py().File(path, "r") as handle:
            array = np.asarray(handle[key][...])
    elif path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        raise ValueError(f"Unsupported volume format: {path.suffix}")
    return torch.from_numpy(array).to(device)


def save_volume(
    volume: torch.Tensor | np.ndarray,
    path: str | Path,
    compression: str | None = None,
    *,
    key: str = "volume",
) -> None:
    """Save a tensor or array to HDF5 or NPY without changing its dtype."""
    path = Path(path)
    array = volume.detach().cpu().numpy() if isinstance(volume, torch.Tensor) else volume
    if path.suffix.lower() in (".h5", ".hdf5"):
        with _h5py().File(path, "w") as handle:
            handle.create_dataset(key, data=array, compression=compression)
    elif path.suffix.lower() == ".npy":
        if compression is not None:
            raise ValueError("NPY does not support compression")
        np.save(path, array, allow_pickle=False)
    else:
        raise ValueError(f"Unsupported volume format: {path.suffix}")
