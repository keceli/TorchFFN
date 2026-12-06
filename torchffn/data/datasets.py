from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from .loaders import load_volume

Shape3D = tuple[int, int, int]


class Sample(TypedDict):
    input: torch.Tensor
    target: torch.Tensor


Transform = Callable[[Sample], Sample]


def _validate_shapes(volume: Shape3D, fov: Shape3D, crop: Shape3D) -> None:
    if any(
        len(shape) != 3 or any(not isinstance(n, int) or n <= 0 for n in shape)
        for shape in (volume, fov, crop)
    ):
        raise ValueError("volume, FOV and crop must be positive 3D integer shapes")
    if any(
        c > f or f > v or f % 2 != 1 or (f - c) % 2
        for v, f, c in zip(volume, fov, crop)
    ):
        raise ValueError(
            "FOV must be odd and fit the volume; crop must fit and be centered"
        )


def _sample(
    raw: np.ndarray,
    labels: np.ndarray,
    center: tuple[int, ...],
    fov: Shape3D,
    crop: Shape3D,
    amplitude: float,
    radius: float,
) -> Sample:
    padding = tuple((n // 2, n // 2) for n in fov)
    slices = tuple(slice(pos, pos + size) for pos, size in zip(center, fov))
    raw_fov = np.pad(raw, padding)[slices]
    label_fov = np.pad(labels, padding)[slices]
    grid = np.ogrid[tuple(slice(0, n) for n in fov)]
    distance = sum((axis - n // 2) ** 2 for axis, n in zip(grid, fov))
    gaussian = amplitude * np.exp(-distance / (2 * radius**2))
    crop_slices = tuple(slice((n - c) // 2, (n + c) // 2) for n, c in zip(fov, crop))
    target = label_fov[crop_slices] == labels[center]
    return {
        "input": torch.from_numpy(
            np.stack((raw_fov, np.zeros_like(raw_fov), gaussian)).astype(np.float32)
        ),
        "target": torch.from_numpy(
            np.ascontiguousarray(target[None], dtype=np.float32)
        ),
    }


class SyntheticDataset(Dataset[Sample]):
    """Deterministic full volumes with samples seeded at the central object."""

    def __init__(
        self,
        num_samples: int = 1000,
        volume_size: Shape3D = (64, 64, 32),
        fov_size: Shape3D = (33, 33, 17),
        center_crop_size: Shape3D = (17, 17, 9),
        seed_amplitude: float = 1.0,
        seed_radius: float = 2.0,
        noise_level: float = 0.1,
        transform: Transform | None = None,
        seed: int = 42,
        num_objects_range: tuple[int, int] = (1, 3),
        object_size_range: tuple[float, float] = (3.0, 8.0),
    ) -> None:
        _validate_shapes(volume_size, fov_size, center_crop_size)
        if (
            num_samples <= 0
            or seed < 0
            or not np.isfinite(noise_level)
            or noise_level < 0
        ):
            raise ValueError(
                "sample count must be positive; seed and noise must be nonnegative"
            )
        if (
            not 0 <= seed_amplitude <= 1
            or not np.isfinite(seed_radius)
            or seed_radius <= 0
        ):
            raise ValueError(
                "seed amplitude must be in [0, 1] and radius must be positive"
            )
        if num_objects_range[0] < 1 or num_objects_range[1] < num_objects_range[0]:
            raise ValueError("num_objects_range must be an increasing positive range")
        if (
            not all(np.isfinite(object_size_range))
            or object_size_range[0] <= 0
            or object_size_range[1] < object_size_range[0]
        ):
            raise ValueError("object_size_range must be an increasing positive range")
        self.num_samples = num_samples
        self.volume_size = volume_size
        self.fov_size = fov_size
        self.center_crop_size = center_crop_size
        self.seed_amplitude = seed_amplitude
        self.seed_radius = seed_radius
        self.noise_level = noise_level
        self.transform = transform
        self.seed = seed
        self.num_objects_range = num_objects_range
        self.object_size_range = object_size_range

    def __len__(self) -> int:
        return self.num_samples

    def volume(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the full aligned raw and integer-labeled volume for an index."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = np.random.default_rng([self.seed, index])
        grid = np.ogrid[tuple(slice(0, n) for n in self.volume_size)]
        labels = np.zeros(self.volume_size, dtype=np.int32)
        count = int(
            rng.integers(self.num_objects_range[0], self.num_objects_range[1] + 1)
        )
        for number in range(1, count + 1):
            center = (
                tuple(n // 2 for n in self.volume_size)
                if number == 1
                else tuple(int(rng.integers(n)) for n in self.volume_size)
            )
            radius = rng.uniform(*self.object_size_range)
            distance = sum(
                (axis - position) ** 2 for axis, position in zip(grid, center)
            )
            labels[(distance <= radius**2) & (labels == 0)] = number
        raw = np.clip(
            0.15
            + 0.7 * (labels > 0)
            + rng.normal(0, self.noise_level, self.volume_size),
            0,
            1,
        ).astype(np.float32)
        return torch.from_numpy(raw), torch.from_numpy(labels)

    def __getitem__(self, index: int) -> Sample:
        raw, labels = self.volume(index)
        center = tuple(n // 2 for n in self.volume_size)
        sample = _sample(
            raw.numpy(),
            labels.numpy(),
            center,
            self.fov_size,
            self.center_crop_size,
            self.seed_amplitude,
            self.seed_radius,
        )
        return self.transform(sample) if self.transform is not None else sample


class EMVolumeDataset(Dataset[Sample]):
    """Sample individual labeled objects from an aligned raw/label volume pair.

    Directory input uses ``<data_dir>/<split>/raw.npy`` and ``labels.npy``
    (or HDF5 equivalents). Background has label zero. A seed is selected
    uniformly from foreground voxels, including at volume boundaries.
    """

    def __init__(
        self,
        data_path: str | Path | None = None,
        label_path: str | Path | None = None,
        volume_size: Shape3D | None = None,
        fov_size: Shape3D = (33, 33, 17),
        center_crop_size: Shape3D = (17, 17, 9),
        seed: int = 42,
        transform: Transform | None = None,
        *,
        data_dir: str | Path | None = None,
        split: str = "train",
        samples_per_volume: int = 100,
        augmentation_config: (
            Mapping[str, Mapping[str, bool | float | list]] | None
        ) = None,
        normalize_method: str = "per_volume",
    ) -> None:
        if (data_path is None) == (data_dir is None):
            raise ValueError("Specify exactly one of data_path and data_dir")
        if data_dir is not None:
            root = Path(data_dir) / split
            raw_paths = [
                root / f"raw{suffix}"
                for suffix in (".npy", ".h5", ".hdf5")
                if (root / f"raw{suffix}").exists()
            ]
            label_paths = [
                root / f"labels{suffix}"
                for suffix in (".npy", ".h5", ".hdf5")
                if (root / f"labels{suffix}").exists()
            ]
            if (
                len(raw_paths) != 1
                or len(label_paths) > 1
                or (label_path is not None and label_paths)
            ):
                raise ValueError(f"Expected one raw and one labels volume in {root}")
            data_path = raw_paths[0]
            if label_paths:
                label_path = label_paths[0]
        if data_path is None:
            raise ValueError("A raw volume is required")
        if label_path is None:
            raise ValueError("A labeled volume is required for object supervision")
        if augmentation_config and any(
            config.get("enabled", False) for config in augmentation_config.values()
        ):
            raise NotImplementedError(
                "Configured augmentation is not supported; use transform"
            )
        if normalize_method not in ("per_volume", "none"):
            raise ValueError(f"Unsupported normalization: {normalize_method}")
        if samples_per_volume <= 0 or seed < 0:
            raise ValueError("samples_per_volume must be positive and seed nonnegative")
        raw = load_volume(data_path).numpy().astype(np.float32)
        labels = load_volume(label_path).numpy()
        if not np.isfinite(raw).all():
            raise ValueError("raw volume must contain finite values")
        if volume_size is not None and tuple(volume_size) != raw.shape:
            raise ValueError("volume_size must match the loaded volume")
        _validate_shapes(tuple(raw.shape), fov_size, center_crop_size)
        if (
            labels.shape != raw.shape
            or labels.dtype.kind not in "bui"
            or (labels < 0).any()
        ):
            raise ValueError(
                "labels must match raw shape and contain nonnegative integer IDs"
            )
        self.foreground = np.argwhere(labels > 0)
        if len(self.foreground) == 0:
            raise ValueError("labels must contain at least one foreground object")
        if normalize_method == "per_volume":
            low, high = float(np.min(raw)), float(np.max(raw))
            raw = (raw - low) / (high - low) if high > low else np.zeros_like(raw)
        self.raw = raw
        self.labels = labels
        self.fov_size = fov_size
        self.center_crop_size = center_crop_size
        self.seed = seed
        self.transform = transform
        self.samples_per_volume = samples_per_volume

    def __len__(self) -> int:
        return self.samples_per_volume

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = np.random.default_rng([self.seed, index])
        center = tuple(
            int(n) for n in self.foreground[rng.integers(len(self.foreground))]
        )
        sample = _sample(
            self.raw,
            self.labels,
            center,
            self.fov_size,
            self.center_crop_size,
            1.0,
            2.0,
        )
        return self.transform(sample) if self.transform is not None else sample
