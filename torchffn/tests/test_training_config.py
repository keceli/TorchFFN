from pathlib import Path

import pytest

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
