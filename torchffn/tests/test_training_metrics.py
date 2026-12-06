from datetime import timedelta
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from torchffn.training import TrainingConfig, TrainingLoop
from torchffn.training.batching import BatchContract, CyclingDistributedSampler, UpdateBatchSampler
import torchffn.training.loop as training_loop


def _samples() -> list[dict[str, torch.Tensor]]:
    return [
        {'input': torch.tensor([value]).reshape(1, 1, 1, 1),
         'target': torch.tensor([target]).reshape(1, 1, 1, 1)}
        for value, target in [(2.0, 1.0), (-2.0, 1.0), (2.0, 0.0),
                              (-1.0, 0.0), (1.0, 1.0), (3.0, 1.0), (-3.0, 0.0)]
    ]


class RecordingWriter:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []
        self.closed = False

    def add_scalar(self, name: str, value: float, step: int) -> None:
        self.scalars.append((name, value, step))

    def close(self) -> None:
        self.closed = True


def _distributed_metrics_worker(rank: int, root: str) -> None:
    torch.distributed.init_process_group('gloo', init_method=(Path(root) / 'rendezvous').as_uri(),
                                         rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        samples = _samples()
        contract = BatchContract(7, 2, 2)
        sampler = CyclingDistributedSampler(samples, rank=rank, contract=contract, seed=19)
        loader = DataLoader(samples, batch_sampler=UpdateBatchSampler(sampler, contract))
        validation = DataLoader(samples[:4] if rank == 0 else samples[4:], batch_size=2)
        model = nn.Conv3d(1, 1, 1, bias=False)
        nn.init.ones_(model.weight)
        loop = TrainingLoop(model, loader, validation, TrainingConfig(
            {}, distributed=True, device='cpu', use_amp=False, optimizer='sgd', learning_rate=0,
            num_epochs=1, val_interval=1, save_dir=root))
        writer = RecordingWriter()
        if rank == 0:
            loop.writer.close()
            loop.writer = writer
        try:
            loop.train()
            logits = torch.stack([sample['input'] for sample in samples])
            target = torch.stack([sample['target'] for sample in samples])
            expected_loss = nn.functional.binary_cross_entropy_with_logits(logits, target).item()
            expected = {'loss': expected_loss, 'accuracy': 5 / 7, 'f1_score': 6 / 8}
            for key, value in expected.items():
                assert loop.train_metrics[key] == pytest.approx(value, abs=1e-6)
                assert loop.val_metrics[key] == pytest.approx(value, abs=1e-6)
            if rank == 0:
                checkpoint = torch.load(Path(root) / 'final_checkpoint.pth', weights_only=False)
                assert checkpoint['loss'] == pytest.approx(expected_loss, abs=1e-6)
                for key, value in expected.items():
                    values = [scalar for name, scalar, step in writer.scalars if name == f'train/{key}' and step == 1]
                    assert values == pytest.approx([value], abs=1e-6)
                    values = [scalar for name, scalar, step in writer.scalars if name == f'val/{key}' and step == 0]
                    assert values == pytest.approx([value], abs=1e-6)
        finally:
            loop.close()
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_metrics_weight_unequal_shards_and_microbatches(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_distributed_metrics_worker, args=(str(tmp_path),), nprocs=2)


def test_local_short_batches_use_sample_weighted_metrics_in_training_and_validation(tmp_path: Path) -> None:
    samples = _samples()
    model = nn.Conv3d(1, 1, 1, bias=False)
    nn.init.ones_(model.weight)
    loop = TrainingLoop(model, DataLoader(samples, batch_size=2), DataLoader(samples, batch_size=2),
                        TrainingConfig({}, device='cpu', use_amp=False, optimizer='sgd', learning_rate=0,
                                       num_epochs=1, val_interval=1, save_dir=str(tmp_path)))
    try:
        loop.train()
        logits = torch.stack([sample['input'] for sample in samples])
        targets = torch.stack([sample['target'] for sample in samples])
        expected = {'loss': nn.functional.binary_cross_entropy_with_logits(logits, targets).item(),
                    'accuracy': 5 / 7, 'f1_score': 6 / 8}
        for key, value in expected.items():
            assert loop.train_metrics[key] == pytest.approx(value, abs=1e-6)
            assert loop.val_metrics[key] == pytest.approx(value, abs=1e-6)
    finally:
        loop.close()


@pytest.mark.parametrize('reduction', ['sum', 'none'])
def test_legacy_loader_rejects_non_mean_loss(tmp_path: Path, reduction: str) -> None:
    with pytest.raises(ValueError, match='mean-reduced'):
        TrainingLoop(nn.Conv3d(1, 1, 1), DataLoader(_samples(), batch_size=2), config=TrainingConfig(
            {}, device='cpu', use_amp=False, loss_config={'type': 'bce', 'reduction': reduction},
            save_dir=str(tmp_path)))


def test_local_partial_checkpoint_restores_weighted_epoch_metrics(tmp_path: Path) -> None:
    samples = _samples()

    def make_loop(directory: str, steps: int, resume: str | None = None) -> TrainingLoop:
        model = nn.Conv3d(1, 1, 1, bias=False)
        nn.init.ones_(model.weight)
        return TrainingLoop(model, DataLoader(samples, batch_size=2), config=TrainingConfig(
            {}, device='cpu', use_amp=False, optimizer='sgd', learning_rate=0, num_epochs=1,
            steps=steps, save_dir=str(tmp_path / directory), resume_from=resume))

    first = make_loop('first', 1)
    try:
        first.train()
    finally:
        first.close()
    resumed = make_loop('resumed', 4, str(tmp_path / 'first' / 'final_checkpoint.pth'))
    try:
        resumed.train()
        logits = torch.stack([sample['input'] for sample in samples])
        targets = torch.stack([sample['target'] for sample in samples])
        assert resumed.train_metrics['loss'] == pytest.approx(
            nn.functional.binary_cross_entropy_with_logits(logits, targets).item(), abs=1e-6)
        assert resumed.train_metrics['accuracy'] == pytest.approx(5 / 7)
        assert resumed.train_metrics['f1_score'] == pytest.approx(6 / 8)
    finally:
        resumed.close()


def _distributed_metric_resume_worker(rank: int, root: str) -> None:
    torch.distributed.init_process_group('gloo', init_method=(Path(root) / 'rendezvous').as_uri(),
                                         rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        samples = _samples() * 2

        def make_loop(directory: str, steps: int, resume: str | None = None) -> TrainingLoop:
            contract = BatchContract(7, 2, 2)
            sampler = CyclingDistributedSampler(samples, rank=rank, contract=contract, seed=19)
            loader = DataLoader(samples, batch_sampler=UpdateBatchSampler(sampler, contract))
            model = nn.Conv3d(1, 1, 1, bias=False)
            nn.init.ones_(model.weight)
            return TrainingLoop(model, loader, config=TrainingConfig(
                {}, distributed=True, device='cpu', use_amp=False, optimizer='sgd', learning_rate=0,
                num_epochs=1, steps=steps, save_step_interval=1, save_dir=str(Path(root) / directory),
                resume_from=resume))

        first = make_loop('first', 1)
        try:
            first.train()
        finally:
            first.close()
        path = Path(root) / 'first' / 'checkpoint_step_1.pth'
        resumed = make_loop('resumed', 2, str(path))
        try:
            resumed.train()
            contract = BatchContract(7, 2, 2)
            indices = [index for shard in range(2) for index in
                       CyclingDistributedSampler(samples, rank=shard, contract=contract, seed=19)]
            logits = torch.stack([samples[index]['input'] for index in indices])
            targets = torch.stack([samples[index]['target'] for index in indices])
            expected_loss = nn.functional.binary_cross_entropy_with_logits(logits, targets).item()
            predictions = logits > 0
            positives = targets > 0.5
            correct = (predictions == positives).sum().item()
            tp = (predictions & positives).sum().item()
            fp = (predictions & ~positives).sum().item()
            fn = (~predictions & positives).sum().item()
            assert resumed.train_metrics['loss'] == pytest.approx(expected_loss, abs=1e-6)
            assert resumed.train_metrics['accuracy'] == pytest.approx(correct / len(indices))
            assert resumed.train_metrics['f1_score'] == pytest.approx(2 * tp / (2 * tp + fp + fn))
        finally:
            resumed.close()
    finally:
        torch.distributed.destroy_process_group()


def test_distributed_step_checkpoint_resumes_global_epoch_metrics(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_distributed_metric_resume_worker, args=(str(tmp_path),), nprocs=2)


def test_partial_epoch_emits_metrics_before_final_checkpoint_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = TrainingLoop(nn.Conv3d(1, 1, 1), DataLoader(_samples(), batch_size=1), config=TrainingConfig(
        {}, device='cpu', use_amp=False, num_epochs=1, steps=2, log_interval=100, save_dir=str(tmp_path)))
    loop.writer.close()
    writer = RecordingWriter()
    loop.writer = writer
    save = loop._save_checkpoint

    def save_after_logging(epoch: int, loss: float, is_final: bool = False, is_step: bool = False) -> None:
        if is_final:
            assert {name for name, _, step in writer.scalars if step == 2} >= {
                'partial/train_loss', 'partial/train_accuracy', 'partial/train_f1_score'}
        save(epoch, loss, is_final=is_final, is_step=is_step)

    monkeypatch.setattr(loop, '_save_checkpoint', save_after_logging)
    try:
        loop.train()
        checkpoint = torch.load(tmp_path / 'final_checkpoint.pth', weights_only=False)
        assert checkpoint['batch_in_epoch'] == 2
        assert checkpoint['loss'] == pytest.approx(loop.train_metrics['loss'])
        assert {name for name, _, step in writer.scalars if step == 2} >= {
            'partial/train_loss', 'partial/train_accuracy', 'partial/train_f1_score'}
        assert not any(name.startswith('epoch/') for name, _, _ in writer.scalars)
        assert not writer.closed
    finally:
        loop.close()
    assert writer.closed


def test_step_checkpoints_are_complete_and_resumable_with_final_checkpoint(tmp_path: Path) -> None:
    samples = _samples()

    def make_loop(directory: str, resume: str | None = None) -> TrainingLoop:
        contract = BatchContract(3, 2, 1)
        sampler = CyclingDistributedSampler(samples, rank=0, contract=contract, seed=19)
        loader = DataLoader(samples, batch_sampler=UpdateBatchSampler(sampler, contract))
        model = nn.Conv3d(1, 1, 1)
        nn.init.constant_(model.weight, 0.2)
        nn.init.zeros_(model.bias)
        return TrainingLoop(model, loader, config=TrainingConfig(
            {}, device='cpu', use_amp=False, num_epochs=1, steps=3, save_step_interval=2,
            save_dir=str(tmp_path / directory), resume_from=resume))

    original = make_loop('original')
    try:
        original.train()
        expected = [parameter.detach().clone() for parameter in original.model.parameters()]
    finally:
        original.close()
    step_path = tmp_path / 'original' / 'checkpoint_step_2.pth'
    saved = torch.load(step_path, weights_only=False)
    assert saved['global_step'] == 2 and saved['batch_in_epoch'] == 4
    assert (tmp_path / 'original' / 'final_checkpoint.pth').exists()
    resumed = make_loop('resumed', str(step_path))
    try:
        resumed.train()
        assert resumed.global_step == 3
        for actual, target in zip(resumed.model.parameters(), expected):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
    finally:
        resumed.close()


def test_epoch_boundary_step_checkpoint_preserves_scheduler_and_epoch_saves(tmp_path: Path) -> None:
    loop = TrainingLoop(nn.Conv3d(1, 1, 1), DataLoader(_samples()[:2]), config=TrainingConfig(
        {}, device='cpu', use_amp=False, num_epochs=1, scheduler='step', save_interval=1,
        save_step_interval=2, save_dir=str(tmp_path)))
    try:
        loop.train()
        checkpoint = torch.load(tmp_path / 'checkpoint_step_2.pth', weights_only=False)
        assert checkpoint['batch_in_epoch'] == 0
        assert checkpoint['scheduler_state_dict'] == loop.scheduler.state_dict()
        assert (tmp_path / 'checkpoint_epoch_0.pth').exists()
        assert (tmp_path / 'final_checkpoint.pth').exists()
    finally:
        loop.close()


@pytest.mark.parametrize('distributed', [False, True])
def test_partial_checkpoint_without_metric_statistics_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, distributed: bool,
) -> None:
    loop = TrainingLoop(nn.Conv3d(1, 1, 1), DataLoader(_samples()), config=TrainingConfig(
        {}, device='cpu', use_amp=False, num_epochs=1, steps=1, save_dir=str(tmp_path)))
    try:
        loop.train()
        path = tmp_path / 'final_checkpoint.pth'
        checkpoint = torch.load(path, weights_only=False)
        del checkpoint['state_by_rank'][0]['epoch_metric_statistics']
        torch.save(checkpoint, path)
        loop.config.distributed = distributed
        monkeypatch.setattr(training_loop.dist, 'get_world_size', lambda: 1)
        monkeypatch.setattr(training_loop.dist, 'all_reduce', lambda value, op: None)
        with pytest.raises(RuntimeError if distributed else ValueError) as caught:
            loop._load_checkpoint(str(path))
        error = caught.value.__cause__ if distributed else caught.value
        assert isinstance(error, ValueError)
        assert 'metric statistics' in str(error)
    finally:
        loop.close()


def test_metric_reduction_failure_never_publishes_local_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = TrainingLoop(nn.Conv3d(1, 1, 1), DataLoader(_samples()), config=TrainingConfig(
        {}, device='cpu', use_amp=False, num_epochs=1, save_dir=str(tmp_path)))
    loop.config.distributed = True

    def fail_reduce(tensor: torch.Tensor, op: torch.distributed.ReduceOp) -> None:
        raise RuntimeError('injected collective failure')

    monkeypatch.setattr(training_loop.dist, 'all_reduce', fail_reduce)
    try:
        with pytest.raises(RuntimeError, match='metric'):
            loop.train()
        assert not list(tmp_path.glob('*.pth'))
    finally:
        loop.close()
