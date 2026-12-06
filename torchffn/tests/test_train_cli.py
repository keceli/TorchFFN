import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import sys
import threading
import weakref
from collections import Counter
from pathlib import Path
from typing import TextIO

import numpy as np
import pytest
import torch
from torch.utils.data import DistributedSampler

from torchffn.data import FIB25Dataset, save_volume
from torchffn.scripts.ffn_train import (
    BalancedDistributedSampler,
    create_dataloader,
    create_dataset,
    load_config,
    parse_args,
    update_config_with_args,
    _resolve_workers,
)
from torchffn.training import TrainingConfig
from torchffn.training.batching import BatchContract, UpdateBatchSampler


def arguments(**overrides: str | int | bool | None) -> argparse.Namespace:
    values = dict(synthetic=False, data_dir=None, num_samples=None, num_workers=0,
                  out_dir=None, batch_size=None, microbatch_size=None, global_batch_size=None, epochs=None,
                  steps=None, distributed=None, seed=None, lr=None, device=None,
                  resume=None, log_interval=None, save_interval=None, recurrent_passes=None)
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.mark.parametrize('data', [{}, {'type': 'fib25'}, {'type': 'em'}])
def test_missing_real_data_never_selects_synthetic(data: dict) -> None:
    with pytest.raises(ValueError):
        create_dataset({'data': data}, arguments())


def test_fib25_rejects_missing_paths_and_overlapping_regions(tmp_path: Path) -> None:
    raw, labels = tmp_path / 'raw', tmp_path / 'labels'
    data = {'type': 'fib25', 'raw_path': str(raw), 'label_path': str(labels),
            'raw_key': 'raw', 'label_key': 'labels', 'raw_axes': [0, 1, 2],
            'label_axes': [0, 1, 2], 'train_region': [[0, 49]] * 3,
            'validation_region': [[48, 99]] * 3}
    with pytest.raises(FileNotFoundError, match='raw_path'):
        create_dataset({'data': data}, arguments())
    raw.touch()
    labels.touch()
    with pytest.raises(ValueError, match='disjoint'):
        create_dataset({'data': data}, arguments())


def test_fib25_configuration_constructs_explicit_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw, labels = tmp_path / 'raw', tmp_path / 'labels'
    raw.touch()
    labels.touch()
    class FakeFIB25:
        def __init__(self, raw_path: str, label_path: str, **layout: dict) -> None:
            self.paths = (raw_path, label_path)
            self.layout = layout

    monkeypatch.setattr('torchffn.scripts.ffn_train.FIB25Dataset', FakeFIB25)
    data = {'type': 'fib25', 'raw_path': str(raw), 'label_path': str(labels),
            'raw_key': 'images/raw', 'label_key': 'segments/ids', 'raw_axes': [2, 0, 1],
            'label_axes': [1, 2, 0], 'train_region': [[0, 49], [3, 52], [7, 56]]}
    dataset = create_dataset({'data': data}, arguments())
    assert dataset.paths == (str(raw), str(labels))
    assert dataset.layout['raw_key'] == 'images/raw' and dataset.layout['label_key'] == 'segments/ids'
    assert dataset.layout['raw_axes'] == (2, 0, 1) and dataset.layout['label_axes'] == (1, 2, 0)
    assert dataset.layout['region'] == (slice(0, 49), slice(3, 52), slice(7, 56))
    assert dataset.layout['preload'] is True
    data['preload'] = False
    assert create_dataset({'data': data}, arguments()).layout['preload'] is False


@pytest.mark.parametrize('preload', [None, 0, 1, 'true', [], {}])
def test_fib25_preload_must_be_boolean(tmp_path: Path, preload) -> None:
    raw, labels = tmp_path / 'raw', tmp_path / 'labels'
    raw.touch()
    labels.touch()
    data = {'type': 'fib25', 'raw_path': str(raw), 'label_path': str(labels),
            'raw_key': 'raw', 'label_key': 'labels', 'raw_axes': [0, 1, 2],
            'label_axes': [0, 1, 2], 'train_region': [[0, 49]] * 3, 'preload': preload}
    with pytest.raises(ValueError, match='data.preload'):
        create_dataset({'data': data}, arguments())


def test_fib25_loader_uses_recurrent_collation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFIB25(FIB25Dataset):
        def __init__(self) -> None:
            pass

        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
            return {'input': torch.full((2, 3, 3, 3), float(index)),
                    'target': torch.full((1, 3, 3, 3), 0.95),
                    'pom_probabilities': torch.full((1, 5, 5, 5), 0.05)}

        def fraction_index(self, cache_path: Path) -> np.ndarray:
            return np.array([0.0, 0.2, 0.4, 0.8])

    monkeypatch.setattr('torchffn.scripts.ffn_train.FIB25Dataset', FakeFIB25)
    config = {'data': {'fraction_cache': str(tmp_path / 'fractions.npz')},
              'batch': {'global_batch_size': 2, 'per_device_batch_size': 2},
              'training': {'device': 'cpu'}}
    loader = create_dataloader(FakeFIB25(), config, arguments())
    batch = next(iter(loader))
    assert set(batch) == {'image', 'target', 'pom_logits', 'starts'}
    assert batch['image'].shape == (2, 1, 3, 3, 3)
    assert batch['pom_logits'].shape == (2, 1, 5, 5, 5)
    torch.testing.assert_close(batch['pom_logits'].sigmoid(), torch.full((2, 1, 5, 5, 5), 0.05))
    assert torch.equal(batch['starts'], torch.ones(2, 3, dtype=torch.int64))
    assert isinstance(loader.sampler, BalancedDistributedSampler)


def test_fib25_loaders_build_nested_cache_once_and_reuse_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('h5py')
    labels_path = tmp_path / 'labels.h5'
    save_volume(np.ones((4, 4, 4), dtype=np.uint8), labels_path, key='labels')
    dataset = FIB25Dataset(labels_path, labels_path, raw_key='labels', label_key='labels',
                           raw_axes=(0, 1, 2), label_axes=(0, 1, 2), region=(slice(0, 4),) * 3,
                           patch_size=(3, 3, 3), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    cache_path = tmp_path / 'cache' / 'nested' / 'fractions.npz'
    config = {'data': {'fraction_cache': str(cache_path)},
              'batch': {'global_batch_size': 2, 'per_device_batch_size': 2},
              'training': {'device': 'cpu'}}
    writing = threading.Event()
    contender = threading.Event()
    release = threading.Event()
    writes: list[Path] = []
    save = np.savez_compressed
    flock = fcntl.flock

    def controlled_write(path: Path, **arrays: np.ndarray | str) -> None:
        writes.append(path)
        writing.set()
        assert release.wait(timeout=30), 'cache writer was not released'
        save(path, **arrays)

    def observed_flock(fd: TextIO, operation: int) -> None:
        if operation == fcntl.LOCK_EX and writing.is_set():
            contender.set()
        flock(fd, operation)

    monkeypatch.setattr(np, 'savez_compressed', controlled_write)
    monkeypatch.setattr(fcntl, 'flock', observed_flock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(create_dataloader, dataset, config, arguments())
            assert writing.wait(timeout=30), 'first loader did not start the cache write'
            second = pool.submit(create_dataloader, dataset, config, arguments())
            assert contender.wait(timeout=30), 'second loader did not attempt the cache lock'
            assert not cache_path.exists()
        finally:
            release.set()
        first_loader = first.result(timeout=30)
        second_loader = second.result(timeout=30)

    assert len(writes) == 1
    with np.load(cache_path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['fractions'], np.ones(len(dataset), dtype=np.float32))
    assert list(first_loader.sampler) == list(second_loader.sampler)


def test_distributed_balanced_sampler_is_repeatable_and_balances_each_rank() -> None:
    fractions = np.array([(class_id + 0.5) / 17 for class_id in range(17) for _ in range(4)])
    dataset = list(range(len(fractions)))
    samplers = [BalancedDistributedSampler(dataset, fractions, rank=rank, world_size=2,
                                           batch_size=17, seed=21) for rank in range(2)]
    initial = [list(sampler) for sampler in samplers]
    for rank, sampler in enumerate(samplers):
        assert isinstance(sampler, DistributedSampler)
        assert sampler.rank == rank and sampler.num_replicas == 2
        assert len(sampler) == len(initial[rank]) == 34
        assert initial[rank] == list(sampler)
        assert Counter(int(fractions[index] * 17) for index in initial[rank]) == {i: 2 for i in range(17)}
    assert set(initial[0]).isdisjoint(initial[1])
    for sampler in samplers:
        sampler.set_epoch(1)
    changed = [list(sampler) for sampler in samplers]
    assert changed != initial
    assert changed == [list(sampler) for sampler in samplers]
    assert set(changed[0]).isdisjoint(changed[1])


def test_uneven_classes_remain_disjoint_across_rank_shards() -> None:
    fractions = np.array([0.1] * 3 + [0.9] * 9)
    dataset = list(range(len(fractions)))
    samplers = [BalancedDistributedSampler(dataset, fractions, rank=rank, world_size=2,
                                           batch_size=6, seed=12) for rank in range(2)]
    shards = [list(sampler) for sampler in samplers]
    assert set(shards[0]).isdisjoint(shards[1])
    for shard in shards:
        assert Counter(int(fractions[index] * 17) for index in shard) == {1: 3, 15: 3}


def test_balanced_sampler_releases_full_class_permutations_before_building_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fractions = np.array([0.1] * 12 + [0.9] * 12)
    sampler = BalancedDistributedSampler(range(24), fractions, rank=1, world_size=3,
                                         batch_size=4, seed=21)
    full_permutations: list[weakref.ReferenceType[np.ndarray]] = []
    default_rng = np.random.default_rng

    class ObservedGenerator:
        def __init__(self, seed) -> None:
            self.generator = default_rng(seed)

        def permutation(self, values: np.ndarray) -> np.ndarray:
            if len(values) == 12:
                assert all(reference() is None for reference in full_permutations)
                result = self.generator.permutation(values)
                full_permutations.append(weakref.ref(result))
                return result
            return self.generator.permutation(values)

    monkeypatch.setattr(np.random, 'default_rng', ObservedGenerator)
    indices = list(sampler)
    assert len(full_permutations) == 2
    assert all(reference() is None for reference in full_permutations)
    assert Counter(int(fractions[index] * 17) for index in indices) == {1: 4, 15: 4}


def test_tiny_balanced_classes_repeat_deterministically_and_keep_class_visits() -> None:
    fractions = np.array([0.1] + [0.9] * 8)
    samplers = [BalancedDistributedSampler(range(9), fractions, rank=rank, world_size=4,
                                           batch_size=4, seed=12) for rank in range(4)]
    indices = [list(sampler) for sampler in samplers]
    class_visits = [[int(fractions[index] * 17) for index in shard] for shard in indices]
    assert all(visits == class_visits[0] for visits in class_visits)
    assert Counter(class_visits[0]) == {1: 2, 15: 2}
    for rank, sampler in enumerate(samplers):
        assert list(sampler) == indices[rank]
        assert indices[rank].count(0) == 2
    large_shards = [set(shard) - {0} for shard in indices]
    assert all(large_shards[rank].isdisjoint(large_shards[other])
               for rank in range(4) for other in range(rank))


def test_batch_contract_requires_actual_global_batch_without_accumulation() -> None:
    dataset = [0] * 16
    config = {'training': {'device': 'cpu'},
              'batch': {'global_batch_size': 8, 'per_device_batch_size': 2}}
    with pytest.raises(ValueError, match='gradient accumulation'):
        create_dataloader(dataset, config, arguments())
    config['batch']['global_batch_size'] = 2
    loader = create_dataloader(dataset, config, arguments())
    assert loader.batch_size == 2
    assert len(loader) == 8


def test_pals_rank_is_applied_before_balanced_sampler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeFIB25(FIB25Dataset):
        def __init__(self) -> None:
            pass

        def __len__(self) -> int:
            return 16

        def fraction_index(self, cache_path: Path) -> np.ndarray:
            return np.linspace(0, 1, 16)

    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_PORT'):
        monkeypatch.setenv(key, 'temporary')
        monkeypatch.delenv(key)
    for key in ('PBS_NODEFILE', 'PMIX_RANK'):
        monkeypatch.delenv(key, raising=False)
    for key, value in {'PALS_RANKID': '1', 'PALS_LOCAL_RANKID': '1', 'PALS_NRANKS': '2'}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr('torchffn.scripts.ffn_train.FIB25Dataset', FakeFIB25)
    config = {'training': {'distributed': True, 'device': 'cpu'},
              'batch': {'global_batch_size': 4, 'per_device_batch_size': 2},
              'data': {'fraction_cache': str(tmp_path / 'fractions.npz')}}
    loader = create_dataloader(FakeFIB25(), config, arguments())
    assert loader.sampler.rank == 1
    assert loader.sampler.num_replicas == 2


def test_paper_defaults_and_smoke_overrides() -> None:
    path = Path(__file__).parents[1] / 'configs' / 'ffn_paper.yaml'
    config = load_config(str(path))
    training = TrainingConfig(model_config=config['model'], **config['training'])
    assert (training.device, training.optimizer, training.learning_rate, training.weight_decay) == ('xpu', 'adam', 0.0012, 0.0)
    assert (training.steps, training.scheduler, training.fov_size, training.use_amp, training.gradient_clip_value) == (8317, 'none', 33, True, 0.7)
    assert training.amp_init_scale == 1024.0
    assert config['batch'] == {'gradient_accumulation': True, 'global_batch_size': 8192, 'microbatch_size': 8}
    assert config['data']['type'] == 'fib25'
    assert training.recurrent_passes == 2
    assert training.save_step_interval == 1000
    update_config_with_args(config, arguments(microbatch_size=2, global_batch_size=2, epochs=1, steps=3,
                                              device='cpu', seed=0, resume='checkpoint', distributed=False))
    assert config['batch'] == {'gradient_accumulation': True, 'global_batch_size': 2, 'microbatch_size': 2}
    assert config['training']['num_epochs'] == 1 and config['training']['steps'] == 3
    assert config['training']['device'] == 'cpu' and config['training']['seed'] == 0
    assert config['training']['resume_from'] == 'checkpoint' and config['training']['distributed'] is False


def test_cli_accepts_bounded_single_device_smoke_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['ffn_train', '--config', 'paper.yaml', '--synthetic',
                                     '--no-distributed', '--batch-size', '1', '--global-batch-size', '1',
                                     '--steps', '3', '--epochs', '1', '--device', 'cpu', '--seed', '0',
                                     '--resume', 'state.pth'])
    args = parse_args()
    config = {'training': {'distributed': True}, 'batch': {'global_batch_size': 8192}}
    update_config_with_args(config, args)
    assert args.synthetic
    assert config['batch'] == {'global_batch_size': 1, 'per_device_batch_size': 1}
    assert config['training'] == {'distributed': False, 'num_epochs': 1, 'steps': 3,
                                  'seed': 0, 'device': 'cpu', 'resume_from': 'state.pth'}


def test_cli_microbatch_override_selects_accumulation_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['ffn_train', '--config', 'paper.yaml',
                                     '--microbatch-size', '3', '--global-batch-size', '5'])
    config = {'batch': {'gradient_accumulation': True, 'global_batch_size': 8192, 'microbatch_size': 8}}
    update_config_with_args(config, parse_args())
    loader = create_dataloader(list(range(5)), config, arguments())
    assert [len(batch) for batch in loader] == [3, 2]


def test_zero_steps_override_is_rejected() -> None:
    with pytest.raises(ValueError, match='steps'):
        update_config_with_args({}, arguments(steps=0))


@pytest.mark.parametrize('interval', [0, -1, True, 1.5, '2'])
def test_save_step_interval_requires_positive_integer(interval) -> None:
    with pytest.raises(ValueError, match='save_step_interval'):
        TrainingConfig({}, save_step_interval=interval)
    with pytest.raises(ValueError, match='save_step_interval'):
        update_config_with_args({'training': {'save_step_interval': interval}}, arguments())


@pytest.mark.parametrize('option', ['--save-interval-steps', '--save-step-interval'])
def test_cli_save_step_interval_overrides_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, option: str,
) -> None:
    path = tmp_path / 'config.yaml'
    path.write_text('model: {}\ntraining:\n  save_step_interval: 5\n')
    assert TrainingConfig.from_yaml(str(path)).save_step_interval == 5
    monkeypatch.setattr(sys, 'argv', ['ffn_train', '--config', str(path), option, '3', '--save-interval', '7'])
    config = load_config(str(path))
    args = parse_args()
    assert args.save_step_interval == 3
    update_config_with_args(config, args)
    training = TrainingConfig({}, **config['training'])
    assert training.save_step_interval == 3 and training.save_interval == 7


def test_cli_omitted_save_interval_steps_preserves_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / 'config.yaml'
    path.write_text('model: {}\ntraining:\n  save_step_interval: 5\n')
    monkeypatch.setattr(sys, 'argv', ['ffn_train', '--config', str(path)])
    config = load_config(str(path))
    update_config_with_args(config, parse_args())
    assert TrainingConfig({}, **config['training']).save_step_interval == 5


@pytest.mark.parametrize('interval', ['0', '-1'])
def test_cli_save_interval_steps_rejects_nonpositive_values(
    monkeypatch: pytest.MonkeyPatch, interval: str,
) -> None:
    monkeypatch.setattr(sys, 'argv', ['ffn_train', '--config', 'paper.yaml', '--save-interval-steps', interval])
    with pytest.raises(ValueError, match='save_step_interval'):
        update_config_with_args({}, parse_args())


def test_cli_save_interval_steps_rejects_noninteger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['ffn_train', '--config', 'paper.yaml', '--save-interval-steps', '1.5'])
    with pytest.raises(SystemExit):
        parse_args()


@pytest.mark.parametrize('world_size,rounds', [(12, 86), (24, 43), (48, 22), (96, 11)])
def test_paper_quotas_preserve_all_samples_and_update_tails(world_size: int, rounds: int) -> None:
    contract = BatchContract(8192, 8, world_size)
    fractions = np.array([0.1] * (world_size * 2) + [0.9] * (world_size * 2))
    dataset = list(range(len(fractions)))
    samplers = [BalancedDistributedSampler(dataset, fractions, rank=rank, world_size=world_size,
                                           batch_size=8, seed=21, contract=contract)
                for rank in range(world_size)]
    batches = [list(UpdateBatchSampler(sampler, contract)) for sampler in samplers]
    assert sum(len(batch) for rank_batches in batches for batch in rank_batches) == 8192
    for rank, rank_batches in enumerate(batches):
        assert len(rank_batches) == rounds
        assert sum(map(len, rank_batches)) == 8192 // world_size + (rank < 8192 % world_size)
        assert all(len(batch) == 8 for batch in rank_batches[:-1])
        assert 1 <= len(rank_batches[-1]) <= 8
        assert rank_batches == list(UpdateBatchSampler(samplers[rank], contract))
    assert all(set(index for batch in batches[rank] for index in batch).isdisjoint(
        set(index for batch in batches[other] for index in batch))
        for rank in range(world_size) for other in range(rank))
    for sampler in samplers:
        sampler.set_epoch(1)
    assert [list(UpdateBatchSampler(sampler, contract)) for sampler in samplers] != batches


def test_accumulation_requires_unambiguous_feasible_contract() -> None:
    dataset = list(range(16))
    config = {'batch': {'gradient_accumulation': True, 'global_batch_size': 5, 'microbatch_size': 2}}
    loader = create_dataloader(dataset, config, arguments())
    assert [len(batch) for batch in loader] == [2, 2, 1] * 4
    config['batch']['per_device_batch_size'] = 2
    with pytest.raises(ValueError, match='ambiguous'):
        create_dataloader(dataset, config, arguments())
    with pytest.raises(ValueError, match='every rank'):
        BatchContract(1, 2, 2)
    with pytest.raises(ValueError, match='equal nonempty'):
        BatchContract(5, 2, 2)


@pytest.mark.parametrize('passes', [0, -1, True, 1.5, '2'])
def test_recurrent_passes_requires_positive_integer(passes) -> None:
    with pytest.raises(ValueError, match='recurrent_passes'):
        TrainingConfig({}, recurrent_passes=passes)
    with pytest.raises(ValueError, match='recurrent_passes'):
        update_config_with_args({}, arguments(recurrent_passes=passes))


def test_cli_recurrence_override_resolves_zero_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['ffn_train', '--config', 'paper.yaml', '--recurrent-passes', '3'])
    config = {'training': {'recurrent_passes': 2}, 'data': {'type': 'fib25'},
              'batch': {'gradient_accumulation': True}}
    args = parse_args()
    update_config_with_args(config, args)
    assert TrainingConfig({}, **config['training']).recurrent_passes == 3
    assert _resolve_workers(config, args) == 0
    config['training']['recurrent_passes'] = 1
    assert _resolve_workers(config, args) == 2
    assert TrainingConfig({}).recurrent_passes == 1


@pytest.mark.parametrize('workers', [None, 0, 1, 2])
def test_recurrence_worker_resolution_rejects_explicit_nonzero(workers: int | None) -> None:
    config = {'training': {'recurrent_passes': 2}, 'data': {'type': 'fib25'},
              'batch': {'gradient_accumulation': True}}
    if workers in (None, 0):
        assert _resolve_workers(config, arguments(num_workers=workers)) == 0
    else:
        with pytest.raises(ValueError, match='zero loader workers'):
            update_config_with_args(config, arguments(num_workers=workers))


@pytest.mark.parametrize('synthetic,data_type,exact', [(True, 'fib25', True), (False, 'em', True),
                                                     (False, 'fib25', False)])
def test_unsupported_recurrence_rejected_before_dataset_or_cache_work(
    tmp_path: Path, synthetic: bool, data_type: str, exact: bool,
) -> None:
    config = {'training': {'recurrent_passes': 2},
              'data': {'type': data_type, 'fraction_cache': str(tmp_path / 'cache' / 'fractions.npz')},
              'batch': {'gradient_accumulation': exact}}
    args = arguments(synthetic=synthetic)
    with pytest.raises(ValueError, match='recurrence requires'):
        create_dataset(config, args)
    with pytest.raises(ValueError, match='recurrence requires'):
        create_dataloader([0], config, args)
    assert not (tmp_path / 'cache').exists()


def test_recurrence_loader_resolves_workers_before_fraction_cache(tmp_path: Path) -> None:
    class FakeFIB25(FIB25Dataset):
        def __init__(self) -> None:
            pass

        def __len__(self) -> int:
            return 3

        def fraction_index(self, path: Path) -> np.ndarray:
            return np.array([0.1, 0.2, 0.3])

    config = {'training': {'recurrent_passes': 2}, 'data': {'type': 'fib25',
              'fraction_cache': str(tmp_path / 'fractions.npz')},
              'batch': {'gradient_accumulation': True, 'global_batch_size': 3, 'microbatch_size': 2}}
    with pytest.raises(ValueError, match='zero loader workers'):
        create_dataloader(FakeFIB25(), config, arguments(num_workers=1))
    assert not (tmp_path / 'fractions.npz.lock').exists()
    loader = create_dataloader(FakeFIB25(), config, arguments(num_workers=None))
    assert loader.num_workers == 0 and isinstance(loader.batch_sampler, UpdateBatchSampler)
