"""Explicit-layout HDF5 patch sampling and balanced coordinate sampling."""

from collections.abc import Iterator, Sequence
import json
import os
from numbers import Integral
from pathlib import Path
import tempfile
from typing import TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .em_dataset import Sample, Shape3D, _sample, _validate_shapes
from .volume import _h5py
from ..phase_trace import phase


class RecurrentBatch(TypedDict):
    image: torch.Tensor
    target: torch.Tensor
    pom_logits: torch.Tensor
    starts: torch.Tensor


class FIB25Dataset(Dataset[Sample]):
    """Enumerate all full patches in an explicitly specified annotated region.

    Keys and axis permutations must come from a compute-node metadata probe.
    ``raw_axes`` and ``label_axes`` map each stored array to common Z,Y,X order.
    ``region`` is a Z,Y,X tuple of half-open slices; its start is included in
    the full 49-voxel patch, not merely the center. By default only that region
    is cached in canonical Z,Y,X order at construction and HDF5 is closed before
    sampling. ``preload=False`` restores per-access reads for memory-constrained
    use. Construct separate datasets with explicitly chosen, disjoint train and
    validation regions; no split is inferred.
    Label 0 is background and 255 is unknown; neither is a positive object.
    Unknown voxels receive 0.05 rather than being excluded from the loss.
    """

    def __init__(
        self,
        raw_path: str | Path,
        label_path: str | Path,
        *,
        raw_key: str,
        label_key: str,
        raw_axes: Shape3D,
        label_axes: Shape3D,
        region: tuple[slice, slice, slice],
        patch_size: Shape3D = (49, 49, 49),
        fov_size: Shape3D = (33, 33, 33),
        center_crop_size: Shape3D = (33, 33, 33),
        raw_offset: float = 0.0,
        raw_scale: float = 1.0,
        preload: bool = True,
    ) -> None:
        if not isinstance(preload, bool):
            raise ValueError("preload must be a boolean")
        if sorted(raw_axes) != [0, 1, 2] or sorted(label_axes) != [0, 1, 2]:
            raise ValueError("axis mappings must be permutations of (0, 1, 2)")
        if raw_scale == 0:
            raise ValueError("raw_scale must be nonzero")
        self.raw_path, self.label_path = Path(raw_path), Path(label_path)
        self.raw_key, self.label_key = raw_key, label_key
        self.raw_axes, self.label_axes = raw_axes, label_axes
        with _h5py().File(self.raw_path, "r") as handle:
            raw_shape = handle[raw_key].shape
        with _h5py().File(self.label_path, "r") as handle:
            label_shape = handle[label_key].shape
        if len(raw_shape) != 3 or len(label_shape) != 3:
            raise ValueError("raw and label datasets must be 3D")
        shape = tuple(raw_shape[axis] for axis in raw_axes)
        if shape != tuple(label_shape[axis] for axis in label_axes):
            raise ValueError("raw and label shapes differ after axis mapping")
        if len(region) != 3 or any(s.start is None or s.stop is None or s.step not in (None, 1) for s in region):
            raise ValueError("region must have explicit start and stop and unit stride on each axis")
        self.start = tuple(int(s.start) for s in region)
        stop = tuple(int(s.stop) for s in region)
        if any(start < 0 or end > size or start >= end for start, end, size in zip(self.start, stop, shape)):
            raise ValueError("region must lie inside both datasets")
        region_shape = tuple(end - start for start, end in zip(self.start, stop))
        _validate_shapes(region_shape, patch_size, fov_size)
        _validate_shapes(patch_size, fov_size, center_crop_size)
        if any(size % 2 == 0 for shape3 in (patch_size, fov_size, center_crop_size) for size in shape3):
            raise ValueError("FIB-25 patch, FOV and crop sizes must be odd")
        self.grid_shape = tuple(size - patch + 1 for size, patch in zip(region_shape, patch_size))
        self.region_shape = region_shape
        self.patch_size, self.fov_size, self.center_crop_size = patch_size, fov_size, center_crop_size
        self.raw_offset, self.raw_scale = raw_offset, raw_scale
        self.preload = preload
        self._region_cache: dict[tuple[Path, str, Shape3D], np.ndarray] = {}
        if preload:
            for path, key, axes in (
                (self.raw_path, self.raw_key, self.raw_axes),
                (self.label_path, self.label_key, self.label_axes),
            ):
                identity = (path, key, tuple(axes))
                if identity not in self._region_cache:
                    with phase('dataset_preload', source='raw' if path == self.raw_path and key == self.raw_key else 'label'):
                        self._region_cache[identity] = self._read_region(path, key, axes)

    def _read_region(self, path: Path, key: str, axes: Shape3D) -> np.ndarray:
        canonical = tuple(slice(start, start + size) for start, size in zip(self.start, self.region_shape))
        storage = tuple(canonical[axes.index(axis)] for axis in range(3))
        with _h5py().File(path, "r") as handle:
            return np.transpose(handle[key][storage], axes)

    def _patch(self, path: Path, key: str, axes: Shape3D, starts: Shape3D) -> np.ndarray:
        if self.preload:
            region = self._region_cache[(path, key, tuple(axes))]
            local_starts = tuple(start - base for start, base in zip(starts, self.start))
            return region[tuple(slice(start, start + size) for start, size in zip(local_starts, self.patch_size))]
        canonical_slices = tuple(slice(start, start + size) for start, size in zip(starts, self.patch_size))
        storage_slices = tuple(canonical_slices[axes.index(axis)] for axis in range(3))
        with _h5py().File(path, "r") as handle:
            return np.transpose(handle[key][storage_slices], axes)

    def __len__(self) -> int:
        return int(np.prod(self.grid_shape))

    def _starts(self, index: int) -> Shape3D:
        if not 0 <= index < len(self):
            raise IndexError(index)
        grid = np.unravel_index(index, self.grid_shape)
        return tuple(int(start + offset) for start, offset in zip(self.start, grid))

    def positive_fraction(self, index: int) -> float:
        """Return the center object's fraction over the complete sample patch."""
        labels = self._patch(self.label_path, self.label_key, self.label_axes, self._starts(index))
        label = labels[tuple(size // 2 for size in self.patch_size)]
        return float(np.mean((labels == label) & (labels > 0) & (labels != 255)))

    def __getitem__(self, index: int) -> Sample:
        starts = self._starts(index)
        raw = self._patch(self.raw_path, self.raw_key, self.raw_axes, starts).astype(np.float32)
        labels = self._patch(self.label_path, self.label_key, self.label_axes, starts)
        raw = (raw - self.raw_offset) / self.raw_scale
        return _sample(raw, labels, self.fov_size, self.center_crop_size)

    @staticmethod
    def collate_recurrent(samples: Sequence[Sample]) -> RecurrentBatch:
        """Collate image FOVs, targets, and full-patch object-mask logits.

        Float32 image and target use the FOV and output crop respectively;
        the full-patch POM is derived from labels, not raw intensities.
        ``starts`` is int64 [B,3], the output crop's start inside the POM,
        not an absolute volume coordinate. The initial POM contains ground truth.
        """
        image = torch.stack([sample["input"][0:1] for sample in samples])
        target = torch.stack([sample["target"] for sample in samples])
        probabilities = torch.stack([sample["pom_probabilities"] for sample in samples])
        starts = torch.tensor(
            [[(outer - fov) // 2 + (fov - inner) // 2 for outer, fov, inner in
              zip(probabilities.shape[-3:], image.shape[-3:], target.shape[-3:])]] * len(samples),
            dtype=torch.int64,
        )
        return {"image": image, "target": target, "pom_logits": torch.logit(probabilities), "starts": starts}

    def fraction_index(self, cache_path: str | Path, *, slab_depth: int = 8) -> np.ndarray:
        """Build or reuse float32 full-patch center-object fractions, in index order.

        Preprocess once outside DataLoader workers. The region is read in slabs,
        then grouped by label; one bounding-box integral image is held at a time.
        Cache provenance includes source path, size, mtime, key, axes,
        region and patch shape. Rebuild after any in-place edit that preserves
        file size and mtime. The output array itself occupies 4 bytes per patch.
        Concurrent builders must use distinct cache paths or be coordinated.
        """
        if slab_depth <= 0:
            raise ValueError("slab_depth must be positive")
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stat = self.label_path.stat()
        provenance = json.dumps({
            "version": 2, "path": str(self.label_path.resolve()), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "key": self.label_key, "axes": self.label_axes,
            "start": self.start, "grid": self.grid_shape, "patch": self.patch_size,
            "background": 0, "unknown": 255,
        }, sort_keys=True)
        if path.is_file():
            with phase('fraction_cache_read'):
                with np.load(path, allow_pickle=False) as cache:
                    if str(cache["provenance"].item()) == provenance and cache["fractions"].shape == (len(self),):
                        return cache["fractions"]
        fractions = np.zeros(self.grid_shape, dtype=np.float32)
        pz, py, px = self.patch_size
        region_shape = tuple(n + p - 1 for n, p in zip(self.grid_shape, self.patch_size))
        with _h5py().File(self.label_path, "r") as handle:
            source = handle[self.label_key]
            labels = np.empty(region_shape, dtype=source.dtype)
            for z in range(0, region_shape[0], slab_depth):
                depth = min(slab_depth, region_shape[0] - z)
                canonical = (
                    slice(self.start[0] + z, self.start[0] + z + depth),
                    slice(self.start[1], self.start[1] + region_shape[1]),
                    slice(self.start[2], self.start[2] + region_shape[2]),
                )
                storage = tuple(canonical[self.label_axes.index(axis)] for axis in range(3))
                labels[z:z + depth] = np.transpose(source[storage], self.label_axes)

        # Sort once rather than scan the complete region once per label. The
        # index array is one intp per voxel; coordinate temporaries are chunked.
        flat_labels = labels.reshape(-1)
        order = np.argsort(flat_labels)
        sorted_labels = flat_labels[order]
        starts = np.concatenate(([0], np.flatnonzero(sorted_labels[1:] != sorted_labels[:-1]) + 1))
        group_labels = sorted_labels[starts]
        ends = np.concatenate((starts[1:], [len(order)]))
        del sorted_labels
        coordinate_chunk = 1_000_000
        result = fractions.reshape(-1)
        for label, begin, end in zip(group_labels, starts, ends):
            if not label > 0 or label == 255:
                continue
            lower = np.array(region_shape, dtype=np.int64)
            upper = np.zeros(3, dtype=np.int64)
            for offset in range(begin, end, coordinate_chunk):
                coords = np.unravel_index(order[offset:min(offset + coordinate_chunk, end)], region_shape)
                lower = np.minimum(lower, [axis.min() for axis in coords])
                upper = np.maximum(upper, [axis.max() + 1 for axis in coords])
            bbox = tuple(slice(int(lo), int(hi)) for lo, hi in zip(lower, upper))
            shape = tuple(int(hi - lo) for lo, hi in zip(lower, upper))
            integral_dtype = np.int64 if np.prod(shape, dtype=np.int64) > np.iinfo(np.int32).max // 4 else np.int32
            integral = np.zeros(tuple(size + 1 for size in shape), dtype=integral_dtype)
            integral[1:, 1:, 1:] = labels[bbox] == label
            for axis in range(3):
                np.cumsum(integral, axis=axis, dtype=integral_dtype, out=integral)

            for offset in range(begin, end, coordinate_chunk):
                coords = np.unravel_index(order[offset:min(offset + coordinate_chunk, end)], region_shape)
                centers = tuple(coord - patch // 2 for coord, patch in zip(coords, self.patch_size))
                valid = ((centers[0] >= 0) & (centers[0] < self.grid_shape[0]) &
                         (centers[1] >= 0) & (centers[1] < self.grid_shape[1]) &
                         (centers[2] >= 0) & (centers[2] < self.grid_shape[2]))
                center_z, center_y, center_x = (axis[valid] for axis in centers)
                z0, y0, x0 = (np.clip(axis - lo, 0, size) for axis, lo, size in zip(
                    (center_z, center_y, center_x), lower, shape))
                z1, y1, x1 = (np.clip(axis + patch - lo, 0, size) for axis, patch, lo, size in zip(
                    (center_z, center_y, center_x), self.patch_size, lower, shape))
                counts = (integral[z1, y1, x1] - integral[z0, y1, x1] - integral[z1, y0, x1]
                          - integral[z1, y1, x0] + integral[z0, y0, x1] + integral[z0, y1, x0]
                          + integral[z1, y0, x0] - integral[z0, y0, x0])
                indices = (center_z * self.grid_shape[1] + center_y) * self.grid_shape[2] + center_x
                result[indices] = counts / (pz * py * px)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary_path, fractions=fractions.reshape(-1), provenance=provenance)
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)
        return fractions.reshape(-1)


class ClassBalancedSampler(Sampler[int]):
    """Sample examples equally often from nonempty positive-fraction classes.

    Fractions correspond in order to dataset indices and must be computed on
    the complete 49^3 center-object masks. The default is the paper's 17 classes;
    its bin edges are unspecified, so equal-width bins are an approximation.
    Set num_classes and optionally pass num_classes - 1 explicit thresholds.
    Empty bins are skipped unless require_all_classes is True.
    The sampler runs in the main process; sample content is worker-independent.
    Call set_epoch for a different deterministic sequence each epoch.
    """

    def __init__(
        self,
        fractions: Sequence[float] | np.ndarray,
        num_samples: int | None = None,
        seed: int = 0,
        bin_edges: Sequence[float] | None = None,
        num_classes: int = 17,
        *,
        require_all_classes: bool = False,
    ) -> None:
        if isinstance(num_classes, bool) or not isinstance(num_classes, Integral) or num_classes < 2:
            raise ValueError("num_classes must be an integer >= 2")
        self.num_classes = int(num_classes)
        fractions_array = np.asarray(fractions, dtype=np.float64)
        edges = np.asarray(
            bin_edges if bin_edges is not None else np.linspace(0, 1, self.num_classes + 1)[1:-1],
            dtype=np.float64,
        )
        if fractions_array.ndim != 1 or not len(fractions_array) or not np.all(np.isfinite(fractions_array)):
            raise ValueError("fractions must be a nonempty finite 1D sequence")
        if np.any((fractions_array < 0) | (fractions_array > 1)):
            raise ValueError("positive fractions must lie in [0, 1]")
        if edges.shape != (self.num_classes - 1,) or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0) or edges[0] <= 0 or edges[-1] >= 1:
            raise ValueError(f"bin_edges must be {self.num_classes - 1} finite strictly increasing thresholds in (0, 1) for {self.num_classes} classes")
        classes = np.searchsorted(edges, fractions_array, side="right")
        self.groups = tuple(np.flatnonzero(classes == class_id) for class_id in range(self.num_classes))
        for class_id, group in enumerate(self.groups):
            if require_all_classes and len(group) == 0:
                raise ValueError(f"class {class_id} of {self.num_classes} classes contains no samples")
        self.active_classes = np.array([class_id for class_id, group in enumerate(self.groups) if len(group)], dtype=np.int64)
        self.num_samples = len(fractions_array) if num_samples is None else num_samples
        if self.num_samples <= 0 or seed < 0:
            raise ValueError("num_samples must be positive and seed nonnegative")
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng([self.seed, self.epoch])
        remaining = self.num_samples
        while remaining:
            classes = rng.permutation(self.active_classes)[:min(remaining, len(self.active_classes))]
            for class_id in classes:
                group = self.groups[int(class_id)]
                yield int(group[int(rng.integers(len(group)))])
            remaining -= len(classes)
