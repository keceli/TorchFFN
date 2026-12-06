"""Deterministic synthetic FFN samples."""

import numpy as np
from torch.utils.data import Dataset

from .em_dataset import Sample, Shape3D, _sample, _validate_shapes


class SyntheticDataset(Dataset[Sample]):
    """Generate indexed synthetic objects, with the center object as the target.

    The random stream is derived from seed and index, so worker scheduling does
    not change samples. The POM is the softened target mask over the generated volume.
    """

    def __init__(
        self,
        num_samples: int = 1000,
        volume_size: Shape3D = (64, 64, 32),
        fov_size: Shape3D = (33, 33, 17),
        center_crop_size: Shape3D = (17, 17, 9),
        num_objects_range: tuple[int, int] = (1, 3),
        object_size_range: tuple[float, float] = (3.0, 8.0),
        noise_level: float = 0.1,
        seed: int = 42,
    ) -> None:
        _validate_shapes(volume_size, fov_size, center_crop_size)
        if num_samples <= 0 or seed < 0 or noise_level < 0:
            raise ValueError("sample count must be positive; seed and noise must be nonnegative")
        if num_objects_range[0] < 1 or num_objects_range[1] < num_objects_range[0]:
            raise ValueError("num_objects_range must be an increasing positive range")
        if object_size_range[0] <= 0 or object_size_range[1] < object_size_range[0]:
            raise ValueError("object_size_range must be an increasing positive range")
        self.num_samples = num_samples
        self.volume_size = volume_size
        self.fov_size = fov_size
        self.center_crop_size = center_crop_size
        self.num_objects_range = num_objects_range
        self.object_size_range = object_size_range
        self.noise_level = noise_level
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        rng = np.random.default_rng([self.seed, index])
        labels = np.zeros(self.volume_size, dtype=np.int32)
        grid = np.ogrid[tuple(slice(0, n) for n in self.volume_size)]
        count = int(rng.integers(self.num_objects_range[0], self.num_objects_range[1] + 1))
        for label in range(1, count + 1):
            center = (
                tuple((volume - fov) // 2 + fov // 2 for volume, fov in zip(self.volume_size, self.fov_size))
                if label == 1
                else tuple(int(rng.integers(n)) for n in self.volume_size)
            )
            radius = rng.uniform(*self.object_size_range)
            distance = sum((axis - position) ** 2 for axis, position in zip(grid, center))
            labels[(distance <= radius**2) & (labels == 0)] = label
        raw = (labels > 0).astype(np.float32)
        raw += rng.normal(0.0, self.noise_level, self.volume_size).astype(np.float32)
        return _sample(raw, labels, self.fov_size, self.center_crop_size)
