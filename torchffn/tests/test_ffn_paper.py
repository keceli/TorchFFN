import math
from collections.abc import Callable

import pytest
import torch
import torch.nn as nn

from torchffn.models import (
    FFN3D,
    CenterCrop3D,
    ResidualBlock3D,
    create_ffn3d_baseline,
    create_ffn3d_small,
)
from torchffn.training.losses import FFNLoss


@pytest.fixture(autouse=True)
def seed_cpu() -> None:
    torch.manual_seed(314159)


@pytest.mark.parametrize("factory", [FFN3D, create_ffn3d_baseline])
def test_paper_default_architecture(factory: Callable[[], FFN3D]) -> None:
    model = factory()

    assert model.input_channels == 2
    assert model.stem[0].in_channels == 2
    assert model.stem[0].out_channels == 32
    assert model.stem[2].in_channels == model.stem[2].out_channels == 32
    assert model.stem[0].kernel_size == model.stem[2].kernel_size == (3, 3, 3)
    assert len(model.blocks) == 11
    assert (
        sum(
            isinstance(m, nn.Conv3d) and m.kernel_size == (3, 3, 3)
            for m in model.modules()
        )
        == 24
    )
    for block in model.blocks:
        assert isinstance(block, ResidualBlock3D)
        assert isinstance(block.shortcut, nn.Identity)
        for conv in (block.conv1, block.conv2):
            assert conv.in_channels == conv.out_channels == 32
            assert conv.kernel_size == (3, 3, 3)
            assert conv.padding == (1, 1, 1)
    assert model.head.in_channels == 32
    assert model.head.out_channels == 1
    assert model.head.kernel_size == (1, 1, 1)


def test_small_factory_defaults_to_two_channels() -> None:
    assert create_ffn3d_small().input_channels == 2


def test_residual_block_uses_preactivation_and_unrectified_skip() -> None:
    block = ResidualBlock3D(1, 1)
    with torch.no_grad():
        block.conv1.weight.zero_()
        block.conv1.bias.fill_(1)
        block.conv1.weight[0, 0, 1, 1, 1] = -1
        block.conv2.weight.zero_()
        block.conv2.bias.zero_()
        block.conv2.weight[0, 0, 1, 1, 1] = -1

    x = torch.tensor([[[[[-2.0, 2.0]]]]])
    torch.testing.assert_close(block(x), torch.tensor([[[[[-3.0, 2.0]]]]]))


def test_forward_crops_full_fov_logits_at_center() -> None:
    model = FFN3D(stem_channels=4, num_blocks=2, center_crop_size=(3, 5, 3))
    x = torch.randn(1, 2, 7, 9, 5)
    logits_before_crop: list[torch.Tensor] = []

    def capture_logits(
        module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        logits_before_crop.append(output)

    handle = model.head.register_forward_hook(capture_logits)
    try:
        result = model(x)
    finally:
        handle.remove()

    assert logits_before_crop[0].shape == (1, 1, 7, 9, 5)
    assert result.shape == (1, 1, 3, 5, 3)
    torch.testing.assert_close(result, logits_before_crop[0][:, :, 2:5, 2:7, 1:4])
    assert isinstance(model.center_crop, CenterCrop3D)


def test_head_applies_relu_before_output_convolution() -> None:
    model = FFN3D(stem_channels=1, num_blocks=0, center_crop_size=1)
    with torch.no_grad():
        for conv in (model.stem[0], model.stem[2]):
            conv.weight.zero_()
            conv.bias.zero_()
        model.stem[2].bias.fill_(-2)
        model.head.weight.fill_(1)
        model.head.bias.fill_(0.5)

    torch.testing.assert_close(
        model(torch.zeros(1, 2, 1, 1, 1)), torch.full((1, 1, 1, 1, 1), 0.5)
    )


def test_convolution_initialization_is_seeded_and_biases_zero() -> None:
    first = FFN3D(stem_channels=4, num_blocks=2)
    torch.manual_seed(314159)
    second = FFN3D(stem_channels=4, num_blocks=2)

    for first_module, second_module in zip(first.modules(), second.modules()):
        if isinstance(first_module, nn.Conv3d):
            assert isinstance(second_module, nn.Conv3d)
            torch.testing.assert_close(first_module.weight, second_module.weight)
            assert torch.count_nonzero(first_module.weight) > 0
            if first_module.bias is not None:
                assert torch.count_nonzero(first_module.bias) == 0


def test_loss_positive_weight_is_buffer_and_moves_with_module() -> None:
    loss = FFNLoss(pos_weight=3.0).to(device="cpu", dtype=torch.float64)
    logits = torch.zeros((1, 1, 1, 1, 2), dtype=torch.float64)
    targets = torch.tensor([[[[[1.0, 0.0]]]]], dtype=torch.float64)

    assert dict(loss.named_buffers())["pos_weight"].device == logits.device
    assert loss.pos_weight.dtype == torch.float64
    assert loss.state_dict()["pos_weight"].item() == 3.0
    torch.testing.assert_close(
        loss(logits, targets), torch.tensor(2 * math.log(2), dtype=torch.float64)
    )
