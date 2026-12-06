import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml


def run_cli(module: str, *args: str | Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def train_checkpoint(tmp_path: Path) -> Path:
    config = {
        "model": {
            "input_channels": 3,
            "stem_channels": 4,
            "num_blocks": 1,
            "block_channels": [4],
            "kernel_size": 3,
            "center_crop_size": [5, 5, 3],
            "use_dilation": False,
            "dropout": 0.0,
        },
        "data": {
            "num_samples": 1,
            "volume_size": [16, 16, 12],
            "fov_size": [9, 9, 7],
            "center_crop_size": [5, 5, 3],
            "num_objects_range": [1, 1],
            "object_size_range": [2.0, 3.0],
        },
        "training": {
            "num_epochs": 1,
            "batch_size": 1,
            "device": "cpu",
            "use_amp": False,
            "save_dir": str(tmp_path / "run"),
        },
    }
    config_path = tmp_path / "train.yaml"
    config_path.write_text(yaml.safe_dump(config))
    run_cli(
        "torchffn.scripts.ffn_train",
        "--config",
        config_path,
        "--model-type",
        "custom",
        "--synthetic",
    )
    return tmp_path / "run" / "final_checkpoint.pth"


@pytest.fixture
def trained_checkpoint(tmp_path: Path) -> Path:
    return train_checkpoint(tmp_path)


@pytest.mark.parametrize("suffix", [".npy", ".h5"])
def test_infer_reads_and_writes_volumes_with_training_checkpoint(
    tmp_path: Path,
    trained_checkpoint: Path,
    suffix: str,
) -> None:
    from torchffn.data import load_volume, save_volume

    raw_path = tmp_path / f"raw{suffix}"
    output_path = tmp_path / f"labels{suffix}"
    raw = torch.zeros((9, 9, 7), dtype=torch.uint8)
    save_volume(raw, raw_path)

    run_cli(
        "torchffn.scripts.ffn_infer",
        "--model",
        trained_checkpoint,
        "--raw",
        raw_path,
        "--out",
        output_path,
        "--device",
        "cpu",
        "--fov-size",
        "9",
        "9",
        "7",
        "--max-steps",
        "1",
    )

    labels = load_volume(output_path)
    assert tuple(labels.shape) == tuple(raw.shape)
    assert np.isfinite(np.asarray(labels)).all()


def test_factory_model_checkpoint_configuration_matches_selected_factory() -> None:
    from torchffn.models import FFN3D
    from torchffn.scripts.ffn_train import create_model

    config: dict = {
        "model": {
            "input_channels": 3,
            "center_crop_size": [5, 5, 3],
            "stem_channels": 7,
            "num_blocks": 2,
            "block_channels": [7],
            "use_dilation": True,
        }
    }
    model = create_model(config, "small")
    restored = FFN3D(**config["model"])
    restored.load_state_dict(model.state_dict())
    assert restored.center_crop_size == model.center_crop_size
    assert len(restored.blocks) == len(model.blocks) == 4
