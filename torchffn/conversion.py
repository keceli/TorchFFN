"""
Convert a Google FFN TensorFlow checkpoint into a TorchFFN state dict.

The TF FFN model is defined in `ffn/training/models/convstack_3d.py`. Variables
live under the `seed_update/` scope and follow the names:
    seed_update/conv0_a/{weights, biases}
    seed_update/conv0_b/{weights, biases}
    seed_update/conv{i}_{a,b}/{weights, biases}    # i = 1 .. depth - 1
    seed_update/conv_lom/{weights, biases}

TF 3D-conv weight layout is (kD, kH, kW, in_ch, out_ch). PyTorch wants
(out_ch, in_ch, kD, kH, kW) — `permute(4, 3, 0, 1, 2)`. Biases need no reshape.

We use `tf.train.load_checkpoint` (no model graph needed), so this works on
any of the released FFN checkpoints (fib25, j0126, ...) without resurrecting
the TF training code.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from .models import ConvStack3DFFN

try:
    import tensorflow as tf  # noqa: F401
    _HAS_TF = True
except Exception:  # pragma: no cover
    _HAS_TF = False


def _read_tf_variables(checkpoint_path: str) -> Dict[str, np.ndarray]:
    if not _HAS_TF:
        raise RuntimeError(
            "tensorflow is required to read TF checkpoints. "
            "Install with `pip install tensorflow`."
        )
    reader = tf.train.load_checkpoint(checkpoint_path)
    shape_map = reader.get_variable_to_shape_map()
    return {name: reader.get_tensor(name) for name in shape_map}


def infer_depth_from_checkpoint(variables: Dict[str, np.ndarray]) -> Tuple[int, int, int]:
    """Returns (depth, features, in_channels) inferred from the variable names."""
    depth = 0
    for name in variables:
        if name.startswith("seed_update/conv") and name.endswith("_a/weights"):
            # extract the integer between 'conv' and '_a'
            tail = name[len("seed_update/conv") : -len("_a/weights")]
            if tail.isdigit():
                depth = max(depth, int(tail) + 1)
    if depth == 0:
        raise ValueError("Could not find any seed_update/convN_a/weights in checkpoint")
    w0 = variables["seed_update/conv0_a/weights"]
    # TF layout: (kD, kH, kW, in_ch, out_ch)
    in_channels = int(w0.shape[3])
    features = int(w0.shape[4])
    return depth, features, in_channels


def convert_tf_checkpoint_to_state_dict(
    checkpoint_path: str,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Read a TF FFN checkpoint and return a `state_dict` for `ConvStack3DFFN`."""
    tf_vars = _read_tf_variables(checkpoint_path)
    depth, features, in_channels = infer_depth_from_checkpoint(tf_vars)

    state: Dict[str, torch.Tensor] = {}

    def _conv(tf_name: str, torch_name: str) -> None:
        w = tf_vars[f"seed_update/{tf_name}/weights"]
        b = tf_vars[f"seed_update/{tf_name}/biases"]
        # TF (kD, kH, kW, Cin, Cout) -> Torch (Cout, Cin, kD, kH, kW)
        w_t = np.transpose(w, (4, 3, 0, 1, 2)).copy()
        state[f"{torch_name}.weight"] = torch.from_numpy(w_t)
        state[f"{torch_name}.bias"] = torch.from_numpy(b.copy())

    _conv("conv0_a", "conv0_a")
    _conv("conv0_b", "conv0_b")
    for i in range(1, depth):
        _conv(f"conv{i}_a", f"res_a.{i - 1}")
        _conv(f"conv{i}_b", f"res_b.{i - 1}")
    _conv("conv_lom", "conv_lom")

    arch = {"depth": depth, "features": features, "in_channels": in_channels}
    return state, arch


def load_tf_checkpoint(checkpoint_path: str) -> ConvStack3DFFN:
    """High-level helper: read TF checkpoint, build a matching model, load weights."""
    state, arch = convert_tf_checkpoint_to_state_dict(checkpoint_path)
    model = ConvStack3DFFN(**arch)
    missing, unexpected = model.load_state_dict(state, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    return model
