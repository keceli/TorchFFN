from pathlib import Path

import numpy as np
import pytest
import torch

from torchffn.data import EMVolumeDataset, SyntheticDataset, load_volume, save_volume


def test_synthetic_sample_is_aligned_with_full_volume_and_seed_object() -> None:
    dataset = SyntheticDataset(
        num_samples=2,
        volume_size=(21, 19, 11),
        fov_size=(9, 9, 5),
        center_crop_size=(5, 5, 3),
        num_objects_range=(5, 5),
        object_size_range=(2.0, 3.0),
        noise_level=0,
    )
    raw, labels = dataset.volume(0)
    sample = dataset[0]
    assert raw.shape == labels.shape == (21, 19, 11)
    assert sample["input"].shape == (3, 9, 9, 5)
    assert torch.equal(sample["input"][0], raw[6:15, 5:14, 3:8])
    assert torch.count_nonzero(sample["input"][1]) == 0
    assert sample["input"][2, 4, 4, 2] == 1
    assert sample["input"][2, 4, 4, 1] < 1
    assert torch.equal(sample["target"][0], (labels[8:13, 7:12, 4:7] == 1).float())
    assert torch.equal(dataset[0]["input"], sample["input"])
    assert not torch.equal(dataset[1]["input"], sample["input"])


def test_em_dataset_uses_only_seed_object_including_boundary(tmp_path: Path) -> None:
    root = tmp_path / "train"
    root.mkdir()
    raw = np.arange(9**3, dtype=np.float32).reshape(9, 9, 9)
    labels = np.zeros((9, 9, 9), dtype=np.int32)
    labels[0, 0, 0] = 7
    labels[0, 0, 1] = 9
    np.save(root / "raw.npy", raw)
    np.save(root / "labels.npy", labels)
    dataset = EMVolumeDataset(
        data_dir=tmp_path,
        split="train",
        fov_size=(5, 5, 5),
        center_crop_size=(3, 3, 3),
        normalize_method="none",
        samples_per_volume=8,
    )
    for index in range(len(dataset)):
        sample = dataset[index]
        assert sample["input"][1].count_nonzero() == 0
        assert sample["input"][2, 2, 2, 2] == 1
        assert sample["target"][0, 1, 1, 1] == 1
        assert sample["target"].sum() == 1
        assert sample["input"][0, 2, 2, 2] in (0, 1)


def test_em_dataset_requires_real_integer_labels(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.npy"
    label_path = tmp_path / "labels.npy"
    np.save(raw_path, np.ones((5, 5, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="labeled volume"):
        EMVolumeDataset(raw_path, fov_size=(5, 5, 5), center_crop_size=(3, 3, 3))
    np.save(label_path, np.ones((5, 5, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="integer IDs"):
        EMVolumeDataset(
            raw_path, label_path, fov_size=(5, 5, 5), center_crop_size=(3, 3, 3)
        )


@pytest.mark.parametrize("suffix", [".npy", ".h5", ".hdf5"])
def test_volume_round_trip_preserves_values_and_dtype(
    tmp_path: Path, suffix: str
) -> None:
    volume = torch.arange(60, dtype=torch.int32).reshape(3, 4, 5)
    path = tmp_path / f"volume{suffix}"
    save_volume(volume, path)
    assert torch.equal(load_volume(path), volume)
    assert load_volume(path).dtype == volume.dtype


def test_volume_io_reports_unsupported_formats(tmp_path: Path) -> None:
    path = tmp_path / "volume.zarr"
    with pytest.raises(ValueError, match="Unsupported volume format"):
        save_volume(torch.zeros(3, 3, 3), path)
    with pytest.raises(ValueError, match="Unsupported volume format"):
        load_volume(path)
