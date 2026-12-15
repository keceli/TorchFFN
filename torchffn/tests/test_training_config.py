from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from torchffn.scripts.ffn_train import create_dataloader, create_dataset, load_config
from torchffn.training import TrainingConfig


def test_from_yaml_loads_model_and_numeric_training_values(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "model:\n  input_channels: 3\n"
        "training:\n  learning_rate: 1e-3\n  weight_decay: 1e-5\n",
        encoding="utf-8",
    )

    config = TrainingConfig.from_yaml(str(config_path))

    assert config.model_config == {"input_channels": 3}
    assert config.learning_rate == pytest.approx(0.001)
    assert config.weight_decay == pytest.approx(0.00001)
    assert isinstance(config.learning_rate, float)
    assert isinstance(config.weight_decay, float)


def test_from_yaml_uses_defaults_when_sections_are_missing(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")

    config = TrainingConfig.from_yaml(str(config_path))

    assert config.model_config == {}
    assert config.learning_rate == 1e-4
    assert config.weight_decay == 1e-5


@pytest.mark.parametrize("name", ["ffn_small.yaml", "ffn_cremi_baseline.yaml"])
def test_shipped_config_constructs_real_labeled_dataset(
    tmp_path: Path, name: str
) -> None:
    config = load_config(str(Path(__file__).parents[1] / "configs" / name))
    root = tmp_path / "train"
    root.mkdir()
    shape = tuple(config["data"]["fov_size"])
    np.save(root / "raw.npy", np.ones(shape, dtype=np.float32))
    np.save(root / "labels.npy", np.ones(shape, dtype=np.int32))
    args = Namespace(synthetic=False, data_dir=str(tmp_path), num_samples=None)

    dataset = create_dataset(config, args)

    assert dataset[0]["input"].shape == (3, *shape)
    assert dataset[0]["target"].shape == (1, *config["data"]["center_crop_size"])


def test_single_batch_worker_default_and_override() -> None:
    dataset = create_dataset(
        {"data": {"num_samples": 1}}, Namespace(synthetic=True, num_samples=1)
    )
    args = Namespace(batch_size=1)
    assert create_dataloader(dataset, {}, args).num_workers == 0
    config = {"data": {"num_workers": 1}}
    assert create_dataloader(dataset, config, args).num_workers == 1
