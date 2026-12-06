"""Patch construction and a directory-backed EM training dataset."""

from pathlib import Path
from typing import Mapping, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from .volume import load_volume

Shape3D = tuple[int, int, int]


class Sample(TypedDict):
    input: torch.Tensor
    target: torch.Tensor
    pom_probabilities: torch.Tensor


def _validate_shapes(volume: Shape3D, fov: Shape3D, crop: Shape3D) -> None:
    if any(len(shape) != 3 or any(n <= 0 for n in shape) for shape in (volume, fov, crop)):
        raise ValueError("volume, FOV and crop must be positive 3D shapes")
    if any(c > f or f > v for v, f, c in zip(volume, fov, crop)):
        raise ValueError("crop must fit within FOV and FOV within volume")


def _center_slices(outer: Shape3D, inner: Shape3D) -> tuple[slice, ...]:
    return tuple(slice((n - m) // 2, (n - m) // 2 + m) for n, m in zip(outer, inner))


def _sample(raw: np.ndarray, labels: np.ndarray, fov: Shape3D, crop: Shape3D) -> Sample:
    """Retain the full soft mask and its FOV and target crops; 255 is not an object."""
    shape = tuple(labels.shape)
    center = tuple((n - size) // 2 + size // 2 for n, size in zip(shape, fov))
    label = labels[center]
    mask = (labels == label) & (labels > 0) & (labels != 255)
    soft = np.where(mask, np.float32(0.95), np.float32(0.05))
    fov_slices = _center_slices(shape, fov)
    raw_fov = np.asarray(raw[fov_slices], dtype=np.float32)
    pom_fov = soft[fov_slices]
    target = pom_fov[_center_slices(fov, crop)]
    return {
        "input": torch.from_numpy(np.stack((raw_fov, pom_fov))),
        "target": torch.from_numpy(np.ascontiguousarray(target[None])),
        "pom_probabilities": torch.from_numpy(soft[None]),
    }


class EMVolumeDataset(Dataset[Sample]):
    """Read ``<data_dir>/<split>/raw.h5`` and ``labels.h5`` with key ``volume``.

    NPY files with the same stems are also supported. This generic convention is
    not a claim about the FIB-25 file layout. Random centers are reproducible by
    sample index regardless of DataLoader worker assignment.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        fov_size: Shape3D = (33, 33, 17),
        center_crop_size: Shape3D = (17, 17, 9),
        samples_per_volume: int = 100,
        augmentation_config: Mapping[str, Mapping[str, bool | float | list]] | None = None,
        normalize_method: str = "per_volume",
        seed: int = 42,
    ) -> None:
        root = Path(data_dir) / split
        raw_paths = [path for path in (root / "raw.h5", root / "raw.hdf5", root / "raw.npy") if path.is_file()]
        label_paths = [path for path in (root / "labels.h5", root / "labels.hdf5", root / "labels.npy") if path.is_file()]
        if len(raw_paths) != 1 or len(label_paths) != 1:
            raise ValueError(f"Expected one raw and one labels volume in {root}")
        if augmentation_config and any(config.get("enabled", False) for config in augmentation_config.values()):
            raise NotImplementedError("EMVolumeDataset does not implement configured augmentations")
        if normalize_method not in ("per_volume", "none"):
            raise ValueError(f"Unsupported normalization: {normalize_method}")
        if samples_per_volume <= 0 or seed < 0:
            raise ValueError("samples_per_volume must be positive and seed nonnegative")
        self.raw = load_volume(raw_paths[0]).numpy().astype(np.float32)
        self.labels = load_volume(label_paths[0]).numpy()
        if self.raw.shape != self.labels.shape:
            raise ValueError("raw and label volumes must have matching shapes")
        _validate_shapes(self.raw.shape, fov_size, center_crop_size)
        if normalize_method == "per_volume":
            mean = self.raw.mean(dtype=np.float64)
            std = self.raw.std(dtype=np.float64)
            self.raw = (self.raw - mean) / (std if std > 0 else 1.0)
        self.fov_size = fov_size
        self.center_crop_size = center_crop_size
        self.samples_per_volume = samples_per_volume
        self.seed = seed

    def __len__(self) -> int:
        return self.samples_per_volume

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = np.random.default_rng([self.seed, index])
        starts = [int(rng.integers(0, n - size + 1)) for n, size in zip(self.raw.shape, self.fov_size)]
        slices = tuple(slice(start, start + size) for start, size in zip(starts, self.fov_size))
        return _sample(self.raw[slices], self.labels[slices], self.fov_size, self.center_crop_size)
