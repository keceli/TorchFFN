import math
from pathlib import Path

import pytest
import torch
import yaml

from torchffn.tests.test_cli import run_cli, train_checkpoint


@pytest.fixture
def trained_checkpoint(tmp_path: Path) -> Path:
    return train_checkpoint(tmp_path)


def test_synthetic_benchmark_loads_trainer_checkpoint_and_reports_metrics(
    tmp_path: Path,
    trained_checkpoint: Path,
) -> None:
    results_path = tmp_path / "benchmark.yaml"
    run_cli(
        "torchffn.scripts.ffn_benchmark",
        "--model",
        trained_checkpoint,
        "--synthetic",
        "--num-samples",
        "2",
        "--batch-size",
        "1",
        "--device",
        "cpu",
        "--warmup-runs",
        "0",
        "--benchmark-runs",
        "1",
        "--metrics",
        "dice",
        "iou",
        "precision",
        "recall",
        "rand",
        "--output",
        results_path,
    )
    results = yaml.safe_load(results_path.read_text())
    assert results["flood_fill"]["num_seeds"] == 1
    assert set(results["metrics"]) == {
        f"{metric}_{stat}"
        for metric in ("dice", "iou", "precision", "recall", "rand")
        for stat in ("mean", "std")
    }
    assert all(math.isfinite(value) for value in results["metrics"].values())


def test_metrics_compare_prediction_against_actual_target() -> None:
    from torchffn.scripts.ffn_benchmark import compute_metrics

    prediction = torch.tensor([[[[[0.9, 0.1, 0.9, 0.1]]]]])
    target = torch.tensor([[[[[1.0, 1.0, 0.0, 0.0]]]]])
    result = compute_metrics(
        prediction, target, ["dice", "iou", "precision", "recall"], 0.5
    )
    assert result["dice_mean"] == pytest.approx(0.5)
    assert result["iou_mean"] == pytest.approx(1 / 3)
    assert result["precision_mean"] == pytest.approx(0.5)
    assert result["recall_mean"] == pytest.approx(0.5)


def test_flood_fill_benchmark_counts_actual_seeds() -> None:
    from torchffn.inference import FloodFillConfig, FloodFillEngine
    from torchffn.models import FFN3D
    from torchffn.scripts.ffn_benchmark import benchmark_flood_fill

    model = FFN3D(stem_channels=2, num_blocks=1, block_channels=[2], center_crop_size=3)
    engine = FloodFillEngine(
        model,
        FloodFillConfig(fov_size=(3, 3, 3), center_crop_size=(3, 3, 3), max_steps=1),
        "cpu",
    )
    result = benchmark_flood_fill(engine, torch.zeros(3, 3, 3), [(1, 1, 1)], 0, 1)
    assert result["num_seeds"] == 1
    assert math.isfinite(result["avg_time_ms"])
