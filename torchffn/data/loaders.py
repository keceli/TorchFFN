from pathlib import Path

import numpy as np
import torch


def load_volume(
    path: str | Path, device: str | torch.device = "cpu", *, key: str = "volume"
) -> torch.Tensor:
    """Load an NPY array or an HDF5 dataset, preserving its dtype."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    elif path.suffix.lower() in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "r") as handle:
            array = np.asarray(handle[key][...])
    else:
        raise ValueError(f"Unsupported volume format: {path.suffix}")
    if array.ndim != 3 or array.dtype.kind not in "buif":
        raise ValueError("Volume must be a 3D real numeric array")
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


def save_volume(
    volume: torch.Tensor | np.ndarray,
    path: str | Path,
    compression: str | None = None,
    *,
    key: str = "volume",
) -> None:
    """Save a 3D tensor or array to NPY or an HDF5 dataset."""
    path = Path(path)
    array = (
        volume.detach().cpu().numpy()
        if isinstance(volume, torch.Tensor)
        else np.asarray(volume)
    )
    if array.ndim != 3 or array.dtype.kind not in "buif":
        raise ValueError("Volume must be a 3D real numeric array")
    if path.suffix.lower() == ".npy":
        if compression is not None:
            raise ValueError("NPY volumes do not support compression")
        np.save(path, array, allow_pickle=False)
    elif path.suffix.lower() in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "w") as handle:
            handle.create_dataset(key, data=array, compression=compression)
    else:
        raise ValueError(f"Unsupported volume format: {path.suffix}")
