import argparse
import json
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from torchffn import phase_trace
from torchffn.data import FIB25Dataset, save_volume
from torchffn.scripts import ffn_train
from torchffn.training import TrainingConfig, TrainingLoop
from torchffn.training.batching import BatchContract, CyclingDistributedSampler, UpdateBatchSampler
from torch.utils.data import DistributedSampler
import torchffn.training.loop as training_loop


def records(output: str) -> list[dict]:
    return [json.loads(line.removeprefix('FFN_PHASE ')) for line in output.splitlines()
            if line.startswith('FFN_PHASE ')]


@pytest.mark.parametrize('setting', [None, '0'])
def test_disabled_trace_emits_nothing_and_never_synchronizes(monkeypatch, capsys, setting):
    if setting is None:
        monkeypatch.delenv('FFN_PHASE_TRACE', raising=False)
    else:
        monkeypatch.setenv('FFN_PHASE_TRACE', setting)
    calls = []
    monkeypatch.setattr(torch.xpu, 'synchronize', calls.append)
    with phase_trace.phase('work', torch.device('xpu:0')):
        print('ordinary output')
    assert capsys.readouterr().out == 'ordinary output\n'
    assert calls == []


def test_trace_uses_monotonic_duration_pals_then_initialized_rank(monkeypatch, capsys):
    monkeypatch.setenv('FFN_PHASE_TRACE', '1')
    monkeypatch.delenv('RANK', raising=False)
    monkeypatch.delenv('WORLD_SIZE', raising=False)
    monkeypatch.setenv('PALS_RANKID', '7')
    monkeypatch.setenv('PALS_NRANKS', '96')
    clock = iter([(100.0, 10.0), (99.0, 12.5), (101.0, 13.0), (102.0, 14.0)])
    monkeypatch.setattr(phase_trace, 'stamp', lambda: next(clock))
    monkeypatch.setattr(phase_trace.dist, 'is_initialized', lambda: False)
    with phase_trace.phase('before', step=3):
        pass
    monkeypatch.setattr(phase_trace.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(phase_trace.dist, 'get_rank', lambda: 2)
    monkeypatch.setattr(phase_trace.dist, 'get_world_size', lambda: 8)
    with phase_trace.phase('after'):
        pass
    before, after = records(capsys.readouterr().out)
    assert (before['rank'], before['world_size'], before['step']) == (7, 96, 3)
    assert (before['start_wall_s'], before['end_wall_s'], before['duration_s']) == (100, 99, 2.5)
    assert (after['rank'], after['world_size'], after['duration_s']) == (2, 8, 1)


def test_xpu_synchronization_is_enabled_only_for_timed_device_work(monkeypatch, capsys):
    monkeypatch.setenv('FFN_PHASE_TRACE', '1')
    calls = []
    monkeypatch.setattr(torch.xpu, 'synchronize', calls.append)
    device = torch.device('xpu:0')
    with phase_trace.phase('device_work', device):
        pass
    with phase_trace.phase('host_work'):
        pass
    assert calls == [device, device]
    assert [record['phase'] for record in records(capsys.readouterr().out)] == ['device_work', 'host_work']


def test_fib25_trace_separates_preload_lock_and_cached_read(tmp_path, monkeypatch, capsys):
    pytest.importorskip('h5py')
    monkeypatch.setenv('FFN_PHASE_TRACE', '1')
    source = tmp_path / 'volume.h5'
    save_volume(np.ones((4, 4, 4), dtype=np.uint8), source, key='labels')
    dataset = FIB25Dataset(source, source, raw_key='labels', label_key='labels',
                           raw_axes=(0, 1, 2), label_axes=(0, 1, 2), region=(slice(0, 4),) * 3,
                           patch_size=(3, 3, 3), fov_size=(3, 3, 3), center_crop_size=(3, 3, 3))
    cache = tmp_path / 'fractions.npz'
    dataset.fraction_index(cache)
    config = {'data': {'fraction_cache': str(cache)}, 'batch': {'per_device_batch_size': 2},
              'training': {'device': 'cpu'}}
    ffn_train.create_dataloader(dataset, config, argparse.Namespace(num_workers=0, synthetic=False))
    phases = [record['phase'] for record in records(capsys.readouterr().out)]
    assert phases == ['dataset_preload', 'fraction_index_lock_wait', 'fraction_cache_read',
                      'fraction_index', 'sampler_construction']


def test_distributed_startup_traces_init_and_wrap_without_process_group(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('FFN_PHASE_TRACE', '1')
    for name, value in {'RANK': '1', 'LOCAL_RANK': '1', 'WORLD_SIZE': '2'}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('PBS_NODEFILE', raising=False)
    initialized = [False]
    monkeypatch.setattr(training_loop.dist, 'is_initialized', lambda: initialized[0])
    monkeypatch.setattr(training_loop.dist, 'get_rank', lambda: 1)
    monkeypatch.setattr(training_loop.dist, 'get_world_size', lambda: 2)
    monkeypatch.setattr(training_loop.dist, 'init_process_group', lambda **kwargs: initialized.__setitem__(0, True))
    monkeypatch.setattr(training_loop.dist, 'destroy_process_group', lambda: None)
    monkeypatch.setattr(training_loop, 'DistributedDataParallel', lambda model, device_ids: model)
    samples = [0, 1]
    loader = DataLoader(samples, sampler=DistributedSampler(samples, num_replicas=2, rank=1))
    loop = TrainingLoop(nn.Conv3d(2, 1, 1), loader, config=TrainingConfig(
        {}, distributed=True, device='cpu', use_amp=False, save_dir=str(tmp_path)))
    loop.close()
    trace = records(capsys.readouterr().out)
    assert {'process_group_init', 'ddp_wrap', 'model_to_device'} <= {r['phase'] for r in trace}
    assert all((r['rank'], r['world_size']) == (1, 2) for r in trace)


class RetainedDataset(FIB25Dataset):
    def __init__(self):
        self.accesses = 0

    def __len__(self):
        return 3

    def __getitem__(self, index):
        self.accesses += 1
        return {'image': torch.full((1, 3, 3, 3), index / 10),
                'target': torch.full((1, 3, 3, 3), 0.2),
                'pom_logits': torch.full((1, 3, 3, 3), 0.4)}


def test_recurrent_update_trace_aggregates_rounds_and_preserves_passes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('FFN_PHASE_TRACE', '1')
    dataset = RetainedDataset()
    contract = BatchContract(3, 2, 1)
    sampler = CyclingDistributedSampler(dataset, rank=0, contract=contract, seed=1)
    loader = DataLoader(dataset, batch_sampler=UpdateBatchSampler(sampler, contract))
    loop = TrainingLoop(nn.Conv3d(2, 1, 1), loader, config=TrainingConfig(
        {}, recurrent_passes=3, device='cpu', use_amp=False, fov_size=3, save_dir=str(tmp_path)))
    try:
        loop._train_epoch(0)
        loop._save_checkpoint(0, 0.5, is_final=True)
    finally:
        loop.close()
    trace = records(capsys.readouterr().out)
    assert dataset.accesses == 3
    assert [(r['step'], r['pass']) for r in trace if r['phase'] == 'update'] == [(0, 0), (1, 1), (2, 2)]
    assert len([r for r in trace if r['phase'] == 'cohort_acquisition']) == 1
    for name in ('batch_acquisition', 'forward', 'backward', 'metric_sync', 'pom_update'):
        assert [(r['step'], r['microbatches']) for r in trace if r['phase'] == name] == [(0, 2), (1, 2), (2, 2)]
    assert {'gradient_clip', 'optimizer_step', 'checkpoint_total', 'checkpoint_state_capture',
            'checkpoint_publish'} <= {r['phase'] for r in trace}
    assert all(r['rank'] == 0 and r['world_size'] == 1 and r['duration_s'] >= 0 for r in trace)


def test_main_traces_startup_without_running_training(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('FFN_PHASE_TRACE', '1')
    monkeypatch.setattr(ffn_train, '_process_start', phase_trace.stamp())
    config_path = tmp_path / 'config.yaml'
    config_path.write_text('model: {}\ntraining:\n  device: cpu\n')
    args = argparse.Namespace(config=str(config_path), synthetic=True, data_dir=None, num_samples=1,
                              num_workers=0, out_dir=None, batch_size=1, microbatch_size=None,
                              global_batch_size=None, epochs=None, steps=None, recurrent_passes=None,
                              distributed=None, seed=None, lr=None, device=None, resume=None,
                              log_interval=None, save_interval=None, model_type='baseline')
    monkeypatch.setattr(ffn_train, 'parse_args', lambda: args)
    monkeypatch.setattr(ffn_train, 'create_model', lambda config, model_type: nn.Conv3d(2, 1, 1))
    monkeypatch.setattr(ffn_train, 'create_dataset', lambda config, args: [0])

    class FakeLoop:
        def __init__(self, **kwargs):
            pass

        def train(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ffn_train, 'TrainingLoop', FakeLoop)
    ffn_train.main()
    phases = {record['phase'] for record in records(capsys.readouterr().out)}
    assert {'process_bootstrap', 'config_load', 'model_construction', 'dataset_construction',
            'dataloader_construction', 'training_loop_construction'} <= phases
