"""Export Google's released FIB-25 model for the Aurora two-channel FFN3D engine."""

import argparse
from pathlib import Path

import torch

from torchffn.conversion import load_tf_checkpoint


def export(prefix: str, output: Path) -> None:
    model = load_tf_checkpoint(prefix).eval()
    if len(model.res_a) != 11 or model.conv0_a.weight.shape[:2] != (32, 2):
        raise ValueError("Expected the released depth-12 two-channel FIB-25 model")
    # Aurora adds the seed after FFN3D.forward, so export only the update layers.
    layers = {"stem.0": model.conv0_a, "stem.2": model.conv0_b, "head": model.conv_lom}
    for i, (a, b) in enumerate(zip(model.res_a, model.res_b)):
        layers[f"blocks.{i}.conv1"] = a
        layers[f"blocks.{i}.conv2"] = b
    state = {
        f"{name}.{key}": value
        for name, layer in layers.items()
        for key, value in layer.state_dict().items()
    }
    config = dict(
        input_channels=2,
        stem_channels=32,
        num_blocks=11,
        block_channels=[32],
        kernel_size=3,
        center_crop_size=33,
        use_dilation=False,
        dropout=0.0,
    )
    with torch.no_grad():
        x = torch.randn(1, 2, 33, 33, 33, generator=torch.Generator().manual_seed(42))
        update = model.forward_logit_update(x[:, :1], x[:, 1:])
    torch.save(
        dict(
            source=Path(prefix).name,
            model_state_dict=state,
            config=dict(model_config=config, fov_size=33),
            control_input=x,
            control_update=update,
        ),
        output,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.prefix, args.output)
