"""Checkpoint layout normalization for the SAM 3 image model.

A checkpoint is the flat ``{tensor name: mx.array}`` mapping that ``mx.load``
returns for a ``.safetensors`` file. Image checkpoints are already named for the
image model and only get their convolution kernels moved to MLX's channels-last
layout. The interactive head checkpoint is already in final MLX form.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal, cast

import mlx.core as mx
import mlx.utils as mlx_utils
from medmlx_core.typing import Tree, UtilsRuntime
from mlx import nn

type NormalizedWeights = dict[str, mx.array]

# PyTorch to MLX kernel layout: Conv2d (out, in, kH, kW) -> (out, kH, kW, in) and
# ConvTranspose2d (in, out, kH, kW) -> (out, kH, kW, in).
_CONV2D_FROM_TORCH = (0, 2, 3, 1)
_CONV_TRANSPOSE2D_FROM_TORCH = (1, 2, 3, 0)
_VALID_LAYOUTS = frozenset({"auto", "pytorch", "mlx"})


def flatten_model_parameters(model: nn.Module) -> NormalizedWeights:
    """Return the model's parameters as a flat ``{dotted_name: mx.array}`` dict."""
    return cast(UtilsRuntime, mlx_utils).tree_flatten(
        cast(Tree[mx.array], model.parameters()), "", None, {}
    )


def normalize_sam3_image_weights(
    weights: Mapping[str, mx.array],
    model: nn.Module,
    *,
    layout: Literal["auto", "pytorch", "mlx"] = "auto",
) -> NormalizedWeights:
    """Return image checkpoint ``weights`` with PyTorch-layout conv kernels in MLX layout.

    Asymmetric 4D kernels whose PyTorch permutation matches the model shape are
    transposed individually (supporting partially converted checkpoints such as
    ``mlx-community/sam3-image``). Symmetric 4D kernels (such as ``(O, 3, 3, 3)``
    or ``(C, C, k, k)``) follow the detected layout of their checkpoint or
    subtree when ``layout == "auto"``, or the explicit ``layout`` override.
    """
    if layout not in _VALID_LAYOUTS:
        raise ValueError(
            f"Unsupported checkpoint layout {layout!r}; use 'auto', 'pytorch', or 'mlx'"
        )
    model_shapes = {
        key: value.shape for key, value in flatten_model_parameters(model).items()
    }
    normalized = dict(weights)
    if layout == "mlx":
        return normalized

    saw_pytorch = False
    saw_mlx = False
    subtree_layout: dict[str, set[str]] = {}
    candidates: list[tuple[str, str, mx.array, tuple[int, int, int, int], bool]] = []
    for name, module in cast(Iterable[tuple[str, nn.Module]], model.named_modules()):
        if isinstance(module, nn.ConvTranspose2d):
            permutation = _CONV_TRANSPOSE2D_FROM_TORCH
        elif isinstance(module, nn.Conv2d):
            permutation = _CONV2D_FROM_TORCH
        else:
            continue
        key = f"{name}.weight"
        value = normalized.get(key)
        if value is None or value.ndim != 4:
            continue
        expected = model_shapes[key]
        matches_mlx = value.shape == expected
        matches_pytorch = tuple(value.shape[axis] for axis in permutation) == expected
        if not matches_pytorch:
            if matches_mlx:
                saw_mlx = True
                prefix = name.rsplit(".", 1)[0] if "." in name else ""
                subtree_layout.setdefault(prefix, set()).add("mlx")
            continue
        prefix = name.rsplit(".", 1)[0] if "." in name else ""
        if not matches_mlx:
            saw_pytorch = True
            subtree_layout.setdefault(prefix, set()).add("pytorch")
            candidates.append((key, prefix, value, permutation, False))
        else:
            candidates.append((key, prefix, value, permutation, True))

    for key, prefix, value, permutation, is_symmetric in candidates:
        if not is_symmetric or layout == "pytorch":
            normalized[key] = mx.transpose(value, permutation)
            continue
        # Symmetric kernel under layout="auto": follow the subtree witness if unambiguous,
        # otherwise follow the checkpoint-wide witness when all asymmetric convs agree.
        local = subtree_layout.get(prefix, set())
        if local == {"pytorch"} or (not local and saw_pytorch and not saw_mlx):
            normalized[key] = mx.transpose(value, permutation)
    return normalized
