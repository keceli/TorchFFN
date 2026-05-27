"""
Faithful PyTorch port of Google's ConvStack3DFFNModel.

Reference TF code: ffn/training/models/convstack_3d.py (Apache 2.0).
Reference paper: Januszewski et al., "High-Precision Automated Reconstruction
of Neurons with Flood-filling Networks", bioRxiv 2017 (doi:10.1101/200675).

Architecture per the paper "Online methods → Architecture" section:
    * 3x3x3 convolutions, SAME padding, 32 features in every layer
      (except the final 1x1x1 voxel-wise output).
    * An input module: conv0_a -> ReLU -> conv0_b (no activation).
    * `depth - 1` full pre-activation residual modules (He et al. 2016):
          in_net = x
          x = relu(x); x = relu(conv_a(x)); x = conv_b(x)
          x = x + in_net
    * Final ReLU, then 1x1x1 conv to 1 output channel.
    * Input has 2 channels: the EM image and the predicted-object-map (POM)
      in *logit* form. The network output is *additive* to the input POM,
      so the returned logits are `seed + logit_update`.
    * Input and output spatial sizes are equal (e.g. 33x33x17).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvStack3DFFN(nn.Module):
    """Drop-in PyTorch equivalent of `ConvStack3DFFNModel`.

    The forward pass returns the *updated* seed in logit space, i.e.
    `seed + conv_lom(features)`. To obtain probabilities, apply sigmoid.
    """

    def __init__(self, depth: int = 9, features: int = 32, in_channels: int = 2):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = depth
        self.features = features
        self.in_channels = in_channels

        # conv0_a / conv0_b — the "input module".
        self.conv0_a = nn.Conv3d(in_channels, features, kernel_size=3, padding=1, bias=True)
        self.conv0_b = nn.Conv3d(features, features, kernel_size=3, padding=1, bias=True)

        # depth - 1 residual modules, each with conv_a + conv_b.
        self.res_a = nn.ModuleList()
        self.res_b = nn.ModuleList()
        for _ in range(1, depth):
            self.res_a.append(nn.Conv3d(features, features, kernel_size=3, padding=1, bias=True))
            self.res_b.append(nn.Conv3d(features, features, kernel_size=3, padding=1, bias=True))

        # Final voxel-wise 1x1x1 conv to a single output channel.
        self.conv_lom = nn.Conv3d(features, 1, kernel_size=1, bias=True)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Mirrors the original (TruncatedNormal, stddev=0.01) as closely as PyTorch allows.
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.trunc_normal_(m.weight, mean=0.0, std=0.01, a=-0.02, b=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_logit_update(self, raw: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
        """Returns only the *update* (before adding back to the seed)."""
        if raw.shape[1] != 1 or seed.shape[1] != 1:
            raise ValueError("raw and seed must each have 1 channel")
        x = torch.cat([raw, seed], dim=1)
        x = F.relu(self.conv0_a(x))
        x = self.conv0_b(x)
        for conv_a, conv_b in zip(self.res_a, self.res_b):
            in_net = x
            x = F.relu(x)
            x = F.relu(conv_a(x))
            x = conv_b(x)
            x = x + in_net
        x = F.relu(x)
        return self.conv_lom(x)

    def forward(self, raw: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
        """Returns the updated seed logits (seed + update), matching `update_seed`.

        Args:
            raw: EM image patch, shape [B, 1, D, H, W] (already normalized).
            seed: Current POM in logit space, shape [B, 1, D, H, W].

        Returns:
            Updated logits of the same spatial shape.
        """
        return seed + self.forward_logit_update(raw, seed)


def make_fib25_model() -> ConvStack3DFFN:
    """Matches the FIB-25 release: depth=12, features=32, 2-channel input."""
    return ConvStack3DFFN(depth=12, features=32, in_channels=2)


def make_paper_model() -> ConvStack3DFFN:
    """Matches the architecture in the paper (8 residuals = depth=9, ~472k params)."""
    return ConvStack3DFFN(depth=9, features=32, in_channels=2)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
