import math
import hashlib
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch
import yaml

from torchffn.scripts import ffn_benchmark as benchmark
from torchffn.models import FFN3D


def test_benchmark_metrics_execute_binary_and_instance_metrics() -> None:
    pred = torch.tensor([[[[[1, 1, 2, 2]]]]])
    target = torch.tensor([[[[[3, 3, 3, 3]]]]])
    results = benchmark.compute_metrics(
        pred, target, ["dice", "iou", "precision", "recall", "vi", "rand", "are"],
        0.5, labels=True,
    )
    assert results["dice_mean"] == pytest.approx(1.0)
    assert results["iou_mean"] == pytest.approx(1.0)
    assert results["precision_mean"] == pytest.approx(1.0)
    assert results["recall_mean"] == pytest.approx(1.0)
    assert results["are"] == pytest.approx(0.5)
    assert results["rand"] == pytest.approx(1 / 3)
    assert (results["vi"], results["vi_split"], results["vi_merge"]) == pytest.approx(
        (math.log(2), math.log(2), 0)
    )


def test_benchmark_rejects_instance_metrics_for_probabilities() -> None:
    with pytest.raises(ValueError):
        benchmark.compute_metrics(torch.ones(1), torch.ones(1), ["are"], 0.5)


@pytest.mark.parametrize('config_key', ['model_config', 'model'])
def test_load_model_reads_training_checkpoint_model_config(tmp_path: Path, config_key: str) -> None:
    config = {"input_channels": 2, "stem_channels": 2, "num_blocks": 0, "center_crop_size": 3}
    model = FFN3D(**config)
    path = tmp_path / "checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": {config_key: config}, "global_step": 17}, path)
    loaded = benchmark.load_model(str(path), "cpu")
    assert loaded.input_channels == 2
    assert loaded.center_crop_size == 3
    assert loaded.stem[0].out_channels == 2
    assert loaded.benchmark_provenance['step'] == 17
    assert loaded.benchmark_provenance['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert loaded.benchmark_provenance['effective_model_config']['kernel_size'] == 3


@pytest.mark.parametrize("device", ["cuda:2", "xpu:1"])
def test_synchronization_uses_requested_accelerator_and_index(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    calls: list[torch.device] = []
    device_type = torch.device(device).type
    monkeypatch.setattr(getattr(torch, device_type), "synchronize", calls.append)
    benchmark.synchronize_device(device)
    assert calls == [torch.device(device)]


def test_cpu_synchronization_does_not_touch_accelerators(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "synchronize", calls.append)
    monkeypatch.setattr(torch.xpu, "synchronize", calls.append)
    benchmark.synchronize_device(torch.device("cpu"))
    assert calls == []


def test_forward_benchmark_uses_model_channels_and_reports_fovs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    class Model(torch.nn.Module):
        input_channels = 2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.shape == (1, 2, 3, 3, 3)
            events.append('forward')
            return x

    times = iter([10.0, 12.0])
    def clock():
        events.append('clock')
        return next(times)
    monkeypatch.setattr(benchmark.time, "perf_counter", clock)
    monkeypatch.setattr(benchmark, "synchronize_device", lambda device: events.append('sync'))
    result = benchmark.benchmark_model_forward(Model(), (3, 3, 3), "cpu", 1, 4)
    assert result["forward_batch_one_avg_time_ms"] == 500
    assert result["forward_batch_one_fovs_per_second"] == 2
    assert result["batch_size"] == 1
    assert result['processed_fovs'] == 4
    assert events == ['forward', 'sync', 'clock', 'forward', 'forward', 'forward', 'forward', 'sync', 'clock']


def test_flood_fill_benchmark_counts_actual_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    events = []
    class Engine:
        device = "cpu"

        def flood_fill_from_seed(
            self, volume: torch.Tensor, seed: tuple[int, int, int]
        ) -> tuple[torch.Tensor, dict]:
            events.append(seed)
            return torch.ones_like(volume) if seed[0] % 2 == 0 else volume, {}

    times = iter([10.0, 12.0])
    def clock():
        events.append('clock')
        return next(times)
    monkeypatch.setattr(benchmark.time, "perf_counter", clock)
    monkeypatch.setattr(benchmark, "synchronize_device", lambda device: events.append('sync'))
    seeds = [(i, 0, 0) for i in range(7)]
    result = benchmark.benchmark_flood_fill(Engine(), torch.zeros(1), seeds, 1, 4)
    assert result["seed_count"] == 5
    assert result['seed_identities'] == [list(seed) for seed in seeds[:5]]
    assert result['measured_seed_calls'] == 20
    assert result['accepted_voxels'] == 12
    assert result['rejected_seeds'] == 8
    assert result["independent_seed_avg_time_ms"] == 100
    assert result["independent_seed_flood_fills_per_second"] == 10
    assert events == seeds[:5] + ['sync', 'clock'] + seeds[:5] * 4 + ['sync', 'clock']


def test_main_uses_paper_fov_and_records_unavailable_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    observed: list[tuple[int, int, int]] = []
    args = SimpleNamespace(
        device="cpu", model="unused", metrics=["dice"], threshold=0.5,
        warmup_runs=0, benchmark_runs=1, synthetic=False, gt=None, pred=None, output=str(tmp_path / 'result.yaml'),
        raw='raw.h5', raw_key='volume', gt_key='stack', pred_key='volume', axes='zyx', region='origin',
        label_provenance='annotation', prediction_provenance='external', input_kind=None, ignore_target_label=[255],
    )
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    monkeypatch.setattr(benchmark, "load_model", lambda path, device: SimpleNamespace(benchmark_provenance={}))

    def forward(model, shape, device, warmup, runs):
        observed.append(shape)
        return {"forward_batch_one_avg_time_ms": 1.0, "forward_batch_one_fovs_per_second": 1000.0}

    monkeypatch.setattr(benchmark, "benchmark_model_forward", forward)
    benchmark.main()
    assert observed == [(33, 33, 33)]
    result = yaml.safe_load((tmp_path / 'result.yaml').read_text())
    assert result['paper_validation']['available'] is False
    assert result['data']['target_key'] == 'stack'
    assert result['data']['axes'] == 'zyx'
    assert result['data']['region'] == 'origin'
    assert result['data']['prediction_provenance'] == 'external'
    assert result['metric_conventions']['instance_target_ignored_labels'] == [0, 255]


def test_real_scoring_requires_declared_kind_and_uses_dataset_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    def loader(path, *, key, device):
        volumes = {('gt.h5', 'stack'): torch.tensor([[[3, 3, 4, 4]]]),
                   ('pred.h5', 'prediction'): torch.tensor([[[1, 1, 1, 2]]])}
        return volumes[(path, key)]
    monkeypatch.setattr(benchmark, 'load_volume', loader)
    options = dict(gt_key='stack', pred_key='prediction', ignored_target_labels=())
    with pytest.raises(ValueError):
        benchmark.benchmark_real_data('gt.h5', 'pred.h5', 'cpu', ['are'], 0.5, input_kind=None, **options)
    with pytest.raises(ValueError):
        benchmark.benchmark_real_data('gt.h5', 'pred.h5', 'cpu', ['are'], 0.5, input_kind='binary', **options)
    result = benchmark.benchmark_real_data('gt.h5', 'pred.h5', 'cpu', ['are'], 0.5, input_kind='instance', **options)
    assert result['are'] == pytest.approx(3 / 5)
    with pytest.raises(ValueError):
        benchmark.benchmark_real_data('gt.h5', 'pred.h5', 'cpu', ['dice'], 0.5, input_kind='binary', **options)


def test_metric_batch_ids_are_independent_and_void_is_excluded() -> None:
    pred = torch.tensor([1, 1, 1, 2, 1, 1, 1, 2]).reshape(2, 1, 1, 1, 4)
    target = torch.tensor([3, 3, 4, 4, 3, 3, 4, 4]).reshape(2, 1, 1, 1, 4)
    result = benchmark.compute_metrics(pred, target, ['are', 'rand', 'vi'], 0.5, labels=True)
    assert result['are'] == pytest.approx(3 / 5)
    assert result['rand'] == pytest.approx(1 / 2)
    assert result['vi'] == pytest.approx(3 * math.log(3) / 4)
    assert result['are_sample_count'] == 2
    target.fill_(255)
    result = benchmark.compute_metrics(pred, target, ['dice', 'are', 'vi'], 0.5,
                                       labels=True, ignored_target_labels=(255,))
    assert result['dice_mean'] is None
    assert result['are'] is None
    assert result['vi'] is None
