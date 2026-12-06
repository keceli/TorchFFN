from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
import torchffn.data.fib25 as fib25

from torchffn.data import (
    ClassBalancedSampler,
    EMVolumeDataset,
    FIB25Dataset,
    SyntheticDataset,
    load_volume,
    save_volume,
)


def test_synthetic_soft_labels_and_aligned_pom() -> None:
    dataset = SyntheticDataset(
        num_samples=1,
        volume_size=(13, 13, 13),
        fov_size=(9, 9, 9),
        center_crop_size=(5, 5, 5),
        num_objects_range=(1, 1),
        object_size_range=(1.5, 1.5),
        noise_level=0,
        seed=7,
    )
    sample = dataset[0]
    assert sample["input"].shape == (2, 9, 9, 9)
    assert sample["target"].shape == (1, 5, 5, 5)
    assert sample["pom_probabilities"].shape == (1, 13, 13, 13)
    assert torch.equal(sample["pom_probabilities"][0, 2:11, 2:11, 2:11], sample["input"][1])
    assert torch.equal(sample["target"][0], sample["input"][1, 2:7, 2:7, 2:7])
    assert torch.equal(torch.unique(sample["target"]), torch.tensor([0.05, 0.95]))
    assert torch.equal(sample["input"][0] > 0, sample["input"][1] == torch.tensor(0.95))
    assert sample["target"][0, 2, 2, 2] == torch.tensor(0.95)


def test_synthetic_index_seed_and_worker_independence() -> None:
    dataset = SyntheticDataset(num_samples=4, volume_size=(11, 11, 11), fov_size=(9, 9, 9), center_crop_size=(5, 5, 5), seed=13)
    same = SyntheticDataset(num_samples=4, volume_size=(11, 11, 11), fov_size=(9, 9, 9), center_crop_size=(5, 5, 5), seed=13)
    different = SyntheticDataset(num_samples=4, volume_size=(11, 11, 11), fov_size=(9, 9, 9), center_crop_size=(5, 5, 5), seed=14)
    assert torch.equal(dataset[2]["input"], same[2]["input"])
    assert torch.equal(dataset[2]["target"], same[2]["target"])
    assert not torch.equal(dataset[2]["input"], different[2]["input"])
    single = list(DataLoader(dataset, batch_size=1, num_workers=0))
    workers = list(DataLoader(dataset, batch_size=1, num_workers=2))
    assert all(torch.equal(a["input"], b["input"]) and torch.equal(a["target"], b["target"]) for a, b in zip(single, workers))


def test_sampler_balances_uneven_fraction_classes_and_epochs() -> None:
    fractions = [(class_id + 0.5) / 17 for class_id in range(17) for _ in range(class_id + 1)]
    sampler = ClassBalancedSampler(fractions, num_samples=17 * 20, seed=9)
    indices = list(sampler)
    assert len(indices) == 340
    assert Counter(int(fractions[index] * 17) for index in indices) == {i: 20 for i in range(17)}
    assert indices == list(ClassBalancedSampler(fractions, num_samples=340, seed=9))
    sampler.set_epoch(1)
    assert indices != list(sampler)
    assert Counter(ClassBalancedSampler([0.0, 1.0], num_samples=20, seed=9)) == {0: 10, 1: 10}


def test_sampler_balances_14_configured_fraction_classes() -> None:
    fractions = [(class_id + 0.5) / 14 for class_id in range(14) for _ in range(class_id + 1)]
    sampler = ClassBalancedSampler(fractions, num_samples=14 * 20, seed=9, num_classes=14)
    indices = list(sampler)
    assert len(sampler) == len(indices) == 280
    assert Counter(int(fractions[index] * 14) for index in indices) == {i: 20 for i in range(14)}
    assert indices == list(ClassBalancedSampler(fractions, num_samples=280, seed=9, num_classes=14))
    sampler.set_epoch(1)
    epoch_indices = list(sampler)
    assert epoch_indices == list(sampler)
    assert epoch_indices != indices


def test_sampler_explicit_17_classes_matches_default() -> None:
    fractions = [(class_id + 0.5) / 17 for class_id in range(17)]
    assert list(ClassBalancedSampler(fractions, seed=9)) == list(ClassBalancedSampler(fractions, seed=9, num_classes=17))
    assert len(ClassBalancedSampler(fractions, num_classes=17)) == len(fractions)


def test_sampler_assigns_explicit_thresholds_to_higher_classes() -> None:
    fractions = [0.1, 0.2, 0.7]
    sampler = ClassBalancedSampler(fractions, 6, 9, [0.2, 0.7], 3)
    assert Counter(sampler) == {0: 2, 1: 2, 2: 2}


@pytest.mark.parametrize("num_classes", [True, False, 0, 1, 2.0, "14"])
def test_sampler_rejects_invalid_class_counts(num_classes: int) -> None:
    with pytest.raises(ValueError, match="num_classes"):
        ClassBalancedSampler([0.0, 1.0], num_classes=num_classes)


@pytest.mark.parametrize("edges", [
    [0.2], [0.2, 0.7, 0.8], [float("nan"), 0.7], [0.2, float("inf")],
    [0.2, 0.2], [0.7, 0.2], [0.0, 0.7], [0.2, 1.0], np.array([[0.2, 0.7]]),
])
def test_sampler_rejects_invalid_thresholds(edges: list[float] | np.ndarray) -> None:
    with pytest.raises(ValueError, match="2 finite strictly increasing thresholds.*3 classes"):
        ClassBalancedSampler([0.0, 0.5, 1.0], bin_edges=edges, num_classes=3)


def test_sampler_reports_empty_class_and_configured_count() -> None:
    with pytest.raises(ValueError, match="class 1 of 3 classes"):
        ClassBalancedSampler([0.0, 1.0], num_classes=3, require_all_classes=True)


def test_volume_hdf5_round_trip_preserves_values_and_key(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "volume.h5"
    volume = torch.arange(60, dtype=torch.int32).reshape(3, 4, 5)
    save_volume(volume, path, compression="gzip", key="nested/labels")
    assert torch.equal(load_volume(path, key="nested/labels"), volume)
    with pytest.raises(KeyError):
        load_volume(path, key="other")


def test_em_dataset_uses_explicit_split_and_crop(tmp_path: Path) -> None:
    root = tmp_path / "train"
    root.mkdir()
    raw = np.arange(9**3, dtype=np.float32).reshape(9, 9, 9)
    labels = np.zeros((9, 9, 9), dtype=np.int32)
    labels[2:7, 2:7, 2:7] = 8
    np.save(root / "raw.npy", raw)
    np.save(root / "labels.npy", labels)
    dataset = EMVolumeDataset(tmp_path, fov_size=(9, 9, 9), center_crop_size=(5, 5, 5), samples_per_volume=1, normalize_method="none")
    sample = dataset[0]
    assert torch.equal(sample["input"][0], torch.from_numpy(raw))
    assert torch.equal(sample["target"], torch.full((1, 5, 5, 5), 0.95))
    expected = torch.full((1, 9, 9, 9), 0.05)
    expected[:, 2:7, 2:7, 2:7] = 0.95
    torch.testing.assert_close(sample["pom_probabilities"], expected)


def test_fib25_explicit_axes_region_and_full_patch_fraction(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    raw = np.arange(7 * 8 * 9, dtype=np.float32).reshape(7, 8, 9)
    labels = np.zeros((7, 8, 9), dtype=np.int32)
    labels[2:5, 3:6, 4:7] = 42
    raw_path = tmp_path / "raw.h5"
    labels_path = tmp_path / "labels.h5"
    save_volume(raw.transpose(2, 0, 1), raw_path, key="images/raw")
    save_volume(labels.transpose(1, 2, 0), labels_path, key="seg/ids")
    dataset = FIB25Dataset(
        raw_path, labels_path, raw_key="images/raw", label_key="seg/ids",
        raw_axes=(1, 2, 0), label_axes=(2, 0, 1),
        region=(slice(1, 6), slice(2, 7), slice(3, 8)),
        patch_size=(5, 5, 5), fov_size=(3, 3, 3), center_crop_size=(1, 1, 1),
    )
    sample = dataset[0]
    assert len(dataset) == 1
    assert sample["input"].shape == (2, 3, 3, 3)
    assert torch.equal(sample["input"][0], torch.from_numpy(raw[2:5, 3:6, 4:7]))
    assert torch.equal(sample["input"][1], torch.full((3, 3, 3), 0.95))
    assert torch.equal(sample["target"], torch.full((1, 1, 1, 1), 0.95))
    assert dataset.positive_fraction(0) == pytest.approx(27 / 125)
    assert torch.equal(dataset.collate_recurrent([sample])["starts"], torch.tensor([[2, 2, 2]]))


def test_fib25_preload_matches_direct_reads_and_closes_hdf5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("h5py")
    raw = np.arange(11 * 12 * 13, dtype=np.float32).reshape(11, 12, 13)
    labels = np.zeros((11, 12, 13), dtype=np.int32)
    labels[2:8, 3:9, 4:10] = 42
    labels[4:7, 5:8, 3:9] = 7
    labels[5, 6, 7] = 255
    raw_path, labels_path = tmp_path / "raw.h5", tmp_path / "labels.h5"
    save_volume(raw.transpose(2, 0, 1), raw_path, key="images/raw")
    save_volume(labels.transpose(1, 2, 0), labels_path, key="seg/ids")
    kwargs = dict(raw_key="images/raw", label_key="seg/ids", raw_axes=(1, 2, 0), label_axes=(2, 0, 1),
                  region=(slice(1, 10), slice(2, 11), slice(3, 12)),
                  patch_size=(5, 5, 5), fov_size=(3, 3, 3), center_crop_size=(1, 1, 1))
    direct = FIB25Dataset(raw_path, labels_path, preload=False, **kwargs)
    preloaded = FIB25Dataset(raw_path, labels_path, preload=True, **kwargs)
    assert preloaded._region_cache
    assert {value.shape for value in preloaded._region_cache.values()} == {(9, 9, 9)}
    indices = (0, 1, 31, len(direct) - 1)
    expected = [(direct[index], direct.positive_fraction(index)) for index in indices]
    with monkeypatch.context() as patch:
        patch.setattr(fib25, "_h5py", lambda: pytest.fail("preloaded sampling reopened HDF5"))
        for index, (expected_sample, expected_fraction) in zip(indices, expected):
            actual = preloaded[index]
            assert all(torch.equal(actual[key], expected_sample[key]) for key in expected_sample)
            assert preloaded.positive_fraction(index) == expected_fraction
    assert FIB25Dataset(raw_path, labels_path, preload=False, **kwargs)._region_cache == {}


def test_fib25_paper_sized_fov_and_background(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "sample.h5"
    labels = np.zeros((49, 49, 49), dtype=np.uint8)
    save_volume(labels, path, key="raw")
    dataset = FIB25Dataset(path, path, raw_key="raw", label_key="raw", raw_axes=(0, 1, 2), label_axes=(0, 1, 2), region=(slice(0, 49),) * 3)
    sample = dataset[0]
    assert sample["input"].shape == (2, 33, 33, 33)
    assert sample["target"].shape == (1, 33, 33, 33)
    assert torch.equal(sample["target"], torch.full((1, 33, 33, 33), 0.05))
    assert dataset.positive_fraction(0) == 0.0


def test_fib25_recurrent_collation_uses_center_object_not_raw(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "sample.h5"
    raw = np.arange(49**3, dtype=np.float32).reshape(49, 49, 49)
    labels = np.zeros((49, 49, 49), dtype=np.uint8)
    labels[6:30, 12:35, 10:38] = 3
    labels[10, 13, 11] = 255
    save_volume(raw, path, key="raw")
    other_raw = tmp_path / "other_raw.h5"
    save_volume(-raw, other_raw, key="raw")
    labels_path = tmp_path / "labels.h5"
    save_volume(labels, labels_path, key="ids")
    kwargs = dict(raw_key="raw", label_key="ids", raw_axes=(0, 1, 2), label_axes=(0, 1, 2),
                  region=(slice(0, 49),) * 3, raw_offset=10, raw_scale=2)
    dataset = FIB25Dataset(path, labels_path, **kwargs)
    different = FIB25Dataset(other_raw, labels_path, **kwargs)
    batch = next(iter(DataLoader([dataset[0], different[0]], batch_size=2, collate_fn=dataset.collate_recurrent)))
    assert batch["image"].shape == batch["target"].shape == (2, 1, 33, 33, 33)
    assert batch["pom_logits"].shape == (2, 1, 49, 49, 49)
    assert batch["image"].dtype == batch["target"].dtype == batch["pom_logits"].dtype == torch.float32
    torch.testing.assert_close(batch["image"][0, 0], torch.from_numpy((raw[8:41, 8:41, 8:41] - 10) / 2))
    expected = torch.full((49, 49, 49), 0.05)
    expected[6:30, 12:35, 10:38] = 0.95
    expected[10, 13, 11] = 0.05
    torch.testing.assert_close(batch["pom_logits"].sigmoid(), expected[None, None].expand(2, -1, -1, -1, -1))
    torch.testing.assert_close(batch["target"], expected[None, None, 8:41, 8:41, 8:41].expand(2, -1, -1, -1, -1))
    torch.testing.assert_close(dataset[0]["pom_probabilities"], expected[None])
    assert torch.equal(dataset[0]["input"][1], expected[8:41, 8:41, 8:41])
    assert torch.equal(batch["starts"], torch.tensor([[8, 8, 8], [8, 8, 8]], dtype=torch.int64))


@pytest.mark.parametrize("center_label", [0, 255])
def test_fib25_background_and_unknown_centers_are_not_positive(tmp_path: Path, center_label: int) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "sample.h5"
    save_volume(np.full((5, 5, 5), center_label, dtype=np.uint8), path, key="data")
    dataset = FIB25Dataset(path, path, raw_key="data", label_key="data", raw_axes=(0, 1, 2),
                           label_axes=(0, 1, 2), region=(slice(0, 5),) * 3,
                           patch_size=(5, 5, 5), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    batch = dataset.collate_recurrent([dataset[0]])
    torch.testing.assert_close(batch["pom_logits"].sigmoid(), torch.full((1, 1, 5, 5, 5), 0.05))
    torch.testing.assert_close(batch["target"], torch.full((1, 1, 3, 3, 3), 0.05))
    assert dataset.positive_fraction(0) == 0.0
    np.testing.assert_array_equal(dataset.fraction_index(tmp_path / "fractions.npz"), [0.0])


def test_fib25_fraction_cache_matches_direct_and_invalidates_region(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "labels.h5"
    labels = (np.indices((8, 7, 6)).sum(axis=0) % 4).astype(np.uint8)
    labels[2:5, 2:5, 2:5] = 255
    save_volume(labels.transpose(1, 2, 0), path, key="labels")
    kwargs = dict(raw_key="labels", label_key="labels", raw_axes=(2, 0, 1), label_axes=(2, 0, 1),
                  patch_size=(3, 3, 3), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    dataset = FIB25Dataset(path, path, region=(slice(0, 7), slice(0, 6), slice(0, 6)), **kwargs)
    cache_path = tmp_path / "cache" / "nested" / "fractions.npz"
    fractions = dataset.fraction_index(cache_path, slab_depth=2)
    np.testing.assert_allclose(fractions, [dataset.positive_fraction(i) for i in range(len(dataset))], rtol=1e-6)
    assert dataset.positive_fraction(21) == 0.0
    assert fractions[21] == 0.0
    with monkeypatch.context() as patch:
        patch.setattr(fib25, "_h5py", lambda: pytest.fail("valid cache reopened HDF5"))
        np.testing.assert_array_equal(dataset.fraction_index(cache_path, slab_depth=1), fractions)
    heldout = FIB25Dataset(path, path, region=(slice(1, 8), slice(0, 6), slice(0, 6)), **kwargs)
    heldout_fractions = heldout.fraction_index(cache_path, slab_depth=1)
    np.testing.assert_allclose(heldout_fractions, [heldout.positive_fraction(i) for i in range(len(heldout))], rtol=1e-6)


@pytest.mark.parametrize("slab_depth", [1, 4, 20])
def test_fib25_fraction_cache_matches_sparse_boundary_labels_and_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slab_depth: int,
) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "labels.h5"
    labels = np.zeros((9, 8, 10), dtype=np.int32)
    labels[1:5, 1:4, 1:5] = 7
    labels[6:8, 5:7, 6:9] = 7
    labels[1:8:2, 2:7:2, 5] = 1003
    labels[3:6, 3:6, 2:5] = 255
    labels[4, 4, 4] = -3
    labels[6, 5, 6] = 100000
    save_volume(labels.transpose(1, 2, 0), path, key="labels")
    dataset = FIB25Dataset(path, path, raw_key="labels", label_key="labels", raw_axes=(2, 0, 1),
                           label_axes=(2, 0, 1), region=(slice(1, 8), slice(1, 7), slice(1, 9)),
                           patch_size=(3, 3, 5), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    cache_path = tmp_path / "cache.npz"
    expected = np.array([dataset.positive_fraction(i) for i in range(len(dataset))], dtype=np.float32)
    fractions = dataset.fraction_index(cache_path, slab_depth=slab_depth)
    np.testing.assert_array_equal(fractions, expected)
    assert fractions.dtype == np.float32
    stat = path.stat()
    provenance = json.dumps({
        "version": 2, "path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "key": "labels", "axes": (2, 0, 1), "start": (1, 1, 1), "grid": (5, 4, 4),
        "patch": (3, 3, 5), "background": 0, "unknown": 255,
    }, sort_keys=True)
    with np.load(cache_path, allow_pickle=False) as cache:
        assert set(cache.files) == {"fractions", "provenance"}
        assert str(cache["provenance"].item()) == provenance
        np.testing.assert_array_equal(cache["fractions"], expected)
    monkeypatch.setattr(fib25, "_h5py", lambda: pytest.fail("valid cache reopened HDF5"))
    np.testing.assert_array_equal(dataset.fraction_index(cache_path, slab_depth=slab_depth), expected)


def test_fib25_fraction_cache_rebuilds_version_one(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "labels.h5"
    save_volume(np.full((3, 3, 3), 255, dtype=np.uint8), path, key="labels")
    dataset = FIB25Dataset(path, path, raw_key="labels", label_key="labels", raw_axes=(0, 1, 2),
                           label_axes=(0, 1, 2), region=(slice(0, 3),) * 3,
                           patch_size=(3, 3, 3), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    cache_path = tmp_path / "fractions.npz"
    dataset.fraction_index(cache_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        provenance = json.loads(str(cache["provenance"].item()))
    provenance["version"] = 1
    provenance.pop("unknown")
    np.savez_compressed(cache_path, fractions=np.ones(1, dtype=np.float32), provenance=json.dumps(provenance, sort_keys=True))
    np.testing.assert_array_equal(dataset.fraction_index(cache_path), [0.0])
    with np.load(cache_path, allow_pickle=False) as cache:
        assert json.loads(str(cache["provenance"].item()))["version"] == 2


def test_fib25_fraction_cache_keeps_previous_file_during_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "labels.h5"
    labels = np.zeros((4, 4, 4), dtype=np.uint8)
    labels[:3, :3, :3] = 1
    save_volume(labels, path, key="labels")
    kwargs = dict(raw_key="labels", label_key="labels", raw_axes=(0, 1, 2), label_axes=(0, 1, 2),
                  patch_size=(3, 3, 3), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    first = FIB25Dataset(path, path, region=(slice(0, 3),) * 3, **kwargs)
    second = FIB25Dataset(path, path, region=(slice(1, 4),) * 3, **kwargs)
    cache_path = tmp_path / "fractions.npz"
    np.testing.assert_array_equal(first.fraction_index(cache_path), [1.0])
    save = np.savez_compressed

    def interrupted_write(temporary_path: Path, **arrays: np.ndarray | str) -> None:
        temporary_path.write_bytes(b"incomplete archive")
        with np.load(cache_path, allow_pickle=False) as published:
            np.testing.assert_array_equal(published["fractions"], [1.0])
        save(temporary_path, **arrays)

    monkeypatch.setattr(fib25.np, "savez_compressed", interrupted_write)
    np.testing.assert_allclose(second.fraction_index(cache_path), [8 / 27], rtol=1e-6)
    with np.load(cache_path, allow_pickle=False) as published:
        np.testing.assert_allclose(published["fractions"], [8 / 27], rtol=1e-6)


def test_fib25_regions_enforce_full_patch_bounds(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    path = tmp_path / "data.h5"
    save_volume(np.arange(10**3, dtype=np.float32).reshape(10, 10, 10), path, key="data")
    kwargs = dict(raw_key="data", label_key="data", raw_axes=(0, 1, 2), label_axes=(0, 1, 2),
                  patch_size=(3, 3, 3), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    train = FIB25Dataset(path, path, region=(slice(0, 5), slice(0, 10), slice(0, 10)), **kwargs)
    validation = FIB25Dataset(path, path, region=(slice(5, 10), slice(0, 10), slice(0, 10)), **kwargs)
    assert train._starts(len(train) - 1) == (2, 7, 7)
    assert validation._starts(0) == (5, 0, 0)
    with pytest.raises(IndexError):
        validation[len(validation)]
    with pytest.raises(ValueError):
        FIB25Dataset(path, path, region=(slice(0, 11), slice(0, 10), slice(0, 10)), **kwargs)
