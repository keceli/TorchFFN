import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from torchffn.data import load_volume, save_volume
from torchffn.inference import FloodFillConfig
from torchffn.inference.tiler import VolumeTiler
from torchffn.models import FFN3D
from torchffn.scripts.ffn_infer import run_inference_large_volume


@pytest.mark.parametrize("halo", [(0, 0, 0), (2, 2, 2), (1, 2, 3)])
@pytest.mark.parametrize("length", [9, 13])
def test_tiles_round_trip_at_clipped_boundaries(
    halo: tuple[int, int, int], length: int
) -> None:
    volume = torch.arange(length**3).reshape(length, length, length)
    tiler = VolumeTiler((length, length, length), (5, 5, 5), halo_size=halo)
    output = torch.zeros_like(volume)

    for index in tiler.get_tile_coords():
        tile = tiler.extract_tile(volume, index)
        tiler.place_tile(output, tile, index, blend_method="overwrite")

    assert torch.equal(output, volume)


@pytest.fixture
def positive_model() -> FFN3D:
    model = FFN3D(
        input_channels=3,
        stem_channels=2,
        num_blocks=1,
        block_channels=[2],
        center_crop_size=(5, 5, 5),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        assert model.head.bias is not None
        model.head.bias.fill_(1.0)
    return model


def test_tiled_inference_preserves_distinct_objects_and_last_boundary(
    positive_model: FFN3D,
) -> None:
    config = FloodFillConfig(
        fov_size=(5, 5, 5),
        center_crop_size=(5, 5, 5),
        move_threshold=1.0,
        max_steps=1,
    )

    labels = run_inference_large_volume(
        positive_model,
        torch.zeros((13, 13, 13)),
        [(1, 1, 1), (12, 12, 12)],
        config,
        "cpu",
        tile_size=(4, 4, 4),
        memory_limit=8.0,
    )

    assert labels[1, 1, 1] > 0
    assert labels[12, 12, 12] > 0
    assert labels[1, 1, 1] != labels[12, 12, 12]
    assert labels[6, 6, 6] == 0


def test_overlap_keeps_later_nonzero_tile_labels(
    positive_model: FFN3D,
) -> None:
    config = FloodFillConfig(
        fov_size=(5, 5, 5), center_crop_size=(5, 5, 5), max_steps=1
    )
    labels = run_inference_large_volume(
        positive_model,
        torch.zeros(9, 5, 5),
        [(3, 1, 1)],
        config,
        "cpu",
        (5, 5, 5),
        8,
    )

    assert labels[2, 1, 1] > 0
    assert labels[3, 1, 1] > 0
    assert labels[2, 1, 1] != labels[3, 1, 1]
    assert labels[3, 1, 1] == labels[5, 1, 1]


def test_cli_tile_size_writes_distinct_boundary_labels(
    tmp_path: Path, positive_model: FFN3D
) -> None:
    model_path = tmp_path / "model.pt"
    raw_path = tmp_path / "raw.npy"
    labels_path = tmp_path / "labels.npy"
    seeds_path = tmp_path / "seeds.csv"
    model_config = {
        "input_channels": 3,
        "stem_channels": 2,
        "num_blocks": 1,
        "block_channels": [2],
        "center_crop_size": (5, 5, 5),
    }
    torch.save(
        {
            "config": {"model": model_config},
            "model_state_dict": positive_model.state_dict(),
        },
        model_path,
    )
    save_volume(torch.zeros(9, 9, 9), raw_path)
    seeds_path.write_text("0,0,0\n8,8,8\n")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torchffn.scripts.ffn_infer",
            "--model",
            str(model_path),
            "--raw",
            str(raw_path),
            "--out",
            str(labels_path),
            "--seeds",
            str(seeds_path),
            "--device",
            "cpu",
            "--fov-size",
            "5",
            "5",
            "5",
            "--max-steps",
            "1",
            "--tile-size",
            "5",
            "5",
            "5",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    labels = load_volume(labels_path)
    assert labels[0, 0, 0] > 0
    assert labels[8, 8, 8] > 0
    assert labels[0, 0, 0] != labels[8, 8, 8]
