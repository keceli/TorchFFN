import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from torchffn.inference import FloodFillConfig, FloodFillEngine
from torchffn.models import FFN3D
from torchffn.scripts.ffn_infer import load_inference_config, load_model
from torchffn.training import TrainingConfig, TrainingLoop


@pytest.mark.parametrize("raw_dtype", [np.float32, np.uint8])
def test_trainer_checkpoint_runs_through_inference_cli(
    tmp_path: Path, raw_dtype: type[np.float32] | type[np.uint8]
) -> None:
    model = FFN3D(input_channels=2, stem_channels=2, num_blocks=0, center_crop_size=3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        assert model.head.bias is not None
        model.head.bias.fill_(1.0)
    loop = TrainingLoop(
        model,
        DataLoader(TensorDataset(torch.tensor([0]))),
        config=TrainingConfig(
            model.get_config(),
            device="cpu",
            use_amp=False,
            fov_size=5,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.config.recurrent_passes = 2
        loop._save_checkpoint(0, 0.5, is_final=True)
    finally:
        loop.close()

    raw_path = tmp_path / "raw.npy"
    output_path = tmp_path / "labels.npy"
    np.save(raw_path, np.full((7, 7, 7), 123, dtype=raw_dtype))
    config_path = tmp_path / "inference.yaml"
    config_path.write_text("inference:\n  max_steps: 2\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torchffn.scripts.ffn_infer",
            "--model",
            str(tmp_path / "final_checkpoint.pth"),
            "--raw",
            str(raw_path),
            "--out",
            str(output_path),
            "--output-format",
            "npy",
            "--device",
            "cpu",
            "--config",
            str(config_path),
            "--max-steps",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = np.zeros((7, 7, 7), dtype=np.int32)
    expected[3, 3, 3] = 1
    np.testing.assert_array_equal(np.load(output_path), expected)


@pytest.mark.parametrize(
    "extension,format_name,accepted",
    [
        (".npy", "npy", True),
        (".h5", "hdf5", True),
        (".hdf5", "hdf5", True),
        (".npy", "hdf5", False),
        (".zarr", "npy", False),
        (".npy", "zarr", False),
    ],
)
def test_cli_output_format_matches_extension(
    monkeypatch: pytest.MonkeyPatch,
    extension: str,
    format_name: str,
    accepted: bool,
) -> None:
    from torchffn.scripts.ffn_infer import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ffn-infer",
            "--model",
            "model.pth",
            "--raw",
            "raw.npy",
            "--out",
            "labels" + extension,
            "--output-format",
            format_name,
        ],
    )
    if accepted:
        assert parse_args().output_format == format_name
    else:
        with pytest.raises(SystemExit) as caught:
            parse_args()
        assert caught.value.code == 2


@pytest.mark.parametrize("raw_dtype", [torch.float32, torch.uint8])
def test_two_channel_inference_initializes_and_updates_pom_probabilities(
    raw_dtype: torch.dtype,
) -> None:
    model = FFN3D(input_channels=2, stem_channels=2, num_blocks=0, center_crop_size=3)
    setattr(model, "recurrent_passes", 2)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        assert model.head.bias is not None
        model.head.bias.fill_(1.0)
    inputs = []
    model.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach().clone())
    )
    config = FloodFillConfig(
        fov_size=(5, 5, 5),
        center_crop_size=(3, 3, 3),
        move_delta=(1, 1, 1),
        max_steps=2,
    )
    engine = FloodFillEngine(model, config, device="cpu")
    mask, stats = engine.flood_fill_from_seed(
        torch.full((7, 7, 7), 123, dtype=raw_dtype), (3, 3, 3)
    )

    expected_initial = torch.full((5, 5, 5), 0.05)
    expected_initial[2, 2, 2] = 0.95
    assert inputs[0].dtype == torch.float32
    torch.testing.assert_close(inputs[0][0, 0], torch.full((5, 5, 5), 123.0))
    torch.testing.assert_close(inputs[0][0, 1], expected_initial)
    assert len(inputs) == 2
    assert stats["steps"] == 2
    # The next FOV is centered at (2, 2, 2); the old seed is at (3, 3, 3).
    expected_seed = torch.sigmoid(torch.logit(torch.tensor(0.95)) + 1)
    expected_background = torch.sigmoid(torch.logit(torch.tensor(0.05)) + 1)
    torch.testing.assert_close(inputs[1][0, 1, 3, 3, 3], expected_seed)
    torch.testing.assert_close(inputs[1][0, 1, 2, 2, 2], expected_background)
    assert mask[3, 3, 3] == 1


def test_early_stop_reports_prediction_statistics() -> None:
    model = FFN3D(input_channels=3, stem_channels=2, num_blocks=0, center_crop_size=3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        assert model.head.bias is not None
        model.head.bias.fill_(-2.0)
    config = FloodFillConfig(
        fov_size=(5, 5, 5),
        center_crop_size=(3, 3, 3),
        stop_threshold=0.2,
        max_steps=5,
    )

    mask, stats = FloodFillEngine(model, config, device="cpu").flood_fill_from_seed(
        torch.zeros(7, 7, 7), (3, 3, 3)
    )

    expected = torch.sigmoid(torch.tensor(-2.0)).item()
    assert stats["steps"] == 1
    assert stats["max_prob"] == pytest.approx(expected)
    assert stats["mean_prob"] == pytest.approx(expected)
    assert stats["frontier_size"] == 0
    assert not mask.any()


@pytest.mark.parametrize("channels", [2, 3])
def test_nonrecurrent_inference_preserves_model_output_and_input_contract(
    channels: int,
) -> None:
    model = FFN3D(
        input_channels=channels, stem_channels=2, num_blocks=0, center_crop_size=3
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        assert model.head.bias is not None
        model.head.bias.fill_(-1.0)
    inputs = []
    model.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach().clone())
    )
    config = FloodFillConfig(
        fov_size=(5, 5, 5), center_crop_size=(3, 3, 3), max_steps=1
    )
    mask, _ = FloodFillEngine(model, config, device="cpu").flood_fill_from_seed(
        torch.zeros(7, 7, 7),
        (3, 3, 3),
    )

    assert not mask.any()
    assert inputs[0].shape == (1, channels, 5, 5, 5)
    if channels == 2:
        assert inputs[0][0, 1, 2, 2, 2] == pytest.approx(0.95)
        assert inputs[0][0, 1, 0, 0, 0] == pytest.approx(0.05)
    else:
        assert not inputs[0][0, 1].any()
        assert inputs[0][0, 2, 2, 2, 2] == 1


def test_legacy_checkpoint_model_key_and_yaml_geometry_override(tmp_path: Path) -> None:
    model = FFN3D(
        input_channels=3, stem_channels=2, num_blocks=0, center_crop_size=(3, 3, 3)
    )
    path = tmp_path / "legacy.pth"
    torch.save(
        {
            "config": {"model": model.get_config(), "fov_size": 5},
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    loaded = load_model(str(path), "cpu")
    config_path = tmp_path / "inference.yaml"
    config_path.write_text("inference:\n  fov_size: [7, 7, 7]\n  max_steps: 4\n")
    args = argparse.Namespace(
        fov_size=None, move_threshold=None, accept_threshold=None, max_steps=None
    )
    config = load_inference_config(str(config_path), args, loaded)

    assert loaded.input_channels == 3
    assert config.fov_size == (7, 7, 7)
    assert config.center_crop_size == (3, 3, 3)
    assert config.max_steps == 4
