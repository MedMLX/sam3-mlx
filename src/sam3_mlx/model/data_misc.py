# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""The ``FindStage`` batch selector and bilinear interpolation for logits and masks."""

from dataclasses import dataclass
from functools import lru_cache
from typing import cast

import mlx.core as mx
import numpy as np
from medmlx_core.typing import MetalKernel

from sam3_mlx.mlx_runtime import evaluate_boundary


@dataclass
class FindStage:
    """Which image and text prompt each batch row uses.

    ``img_ids`` and ``text_ids`` are ``(B,)`` int64 indices into the backbone's
    images and text prompts. Box and point prompts travel separately as a
    ``geometry_encoders.Prompt``.
    """

    img_ids: mx.array
    text_ids: mx.array


@lru_cache(maxsize=128)
def upsample_weights_1d(in_size: int, out_size: int) -> tuple[mx.array, mx.array]:
    """Cache 2-tap bilinear upsample indices (int32) and weights (float32) on device."""
    scale = np.float32(in_size / out_size)
    source = (np.arange(out_size, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(
        0.5
    )
    raw0 = np.floor(source).astype(np.int64)
    w1 = (source - raw0.astype(np.float32)).astype(np.float32)
    w0 = (np.float32(1.0) - w1).astype(np.float32)
    i0 = np.clip(raw0, 0, in_size - 1).astype(np.int32)
    i1 = np.clip(raw0 + 1, 0, in_size - 1).astype(np.int32)
    indices = mx.array(np.stack((i0, i1), axis=1), dtype=mx.int32)
    coefficients = mx.array(np.stack((w0, w1), axis=1), dtype=mx.float32)
    evaluate_boundary(indices, coefficients)
    return indices, coefficients


def interpolate(input: mx.array, size: tuple[int, int]) -> mx.array:
    """Bilinearly resize an NCHW array to ``size`` ``(H, W)``.

    Matches ``torch.nn.functional.interpolate`` with ``mode="bilinear"`` and
    ``align_corners=False``, at exactly the requested size. An empty input yields
    zeros of the output shape.

    Raises:
        ValueError: If both the batch and channel dimensions are empty.
    """
    out_h, out_w = size
    if input.size == 0:
        if input.ndim == 4 and input.shape[0] == 0 and input.shape[1] == 0:
            raise ValueError(
                "interpolate does not support tensors with both empty batch "
                "and channel dimensions."
            )
        return mx.zeros((*input.shape[:-2], out_h, out_w), dtype=input.dtype)

    in_h, in_w = int(input.shape[-2]), int(input.shape[-1])
    iy, wy = upsample_weights_1d(in_h, out_h)
    ix, wx = upsample_weights_1d(in_w, out_w)
    rows = (
        mx.take(input, iy[:, 0], axis=-2) * wy[:, 0, None]
        + mx.take(input, iy[:, 1], axis=-2) * wy[:, 1, None]
    )
    out = mx.take(rows, ix[:, 0], axis=-1) * wx[:, 0] + mx.take(rows, ix[:, 1], axis=-1) * wx[:, 1]
    return out.astype(input.dtype)


@lru_cache(maxsize=1)
def _binary_resize_kernel() -> MetalKernel:
    """Resize to Boolean masks without materializing full-size FP32 intermediates."""
    return cast(
        MetalKernel,
        mx.fast.metal_kernel(
            name="sam3_resize_binary",
            input_names=["block", "iy", "wy", "ix", "wx"],
            output_names=["out"],
            compile_options={"math_mode": "safe"},
            source="""
                // Match interpolate's vertical-then-horizontal FP32 rounding.
                #pragma clang fp contract(off)
                uint x = thread_position_in_grid.x;
                uint y = thread_position_in_grid.y;
                uint n = thread_position_in_grid.z;
                size_t width = block_shape[2];
                size_t src = size_t(n) * block_shape[1] * width;
                size_t row0 = src + iy[2 * y] * width;
                size_t row1 = src + iy[2 * y + 1] * width;
                uint x0 = ix[2 * x];
                uint x1 = ix[2 * x + 1];
                float a = block[row0 + x0] * wy[2 * y] + block[row1 + x0] * wy[2 * y + 1];
                float b = block[row0 + x1] * wy[2 * y] + block[row1 + x1] * wy[2 * y + 1];
                float z = a * wx[2 * x] + b * wx[2 * x + 1];
                size_t dst = (size_t(n) * iy_shape[0] + y) * ix_shape[0] + x;
                // Grounding uses sigmoid > 0.5. A tiny positive value can round
                // to 0.5 on MLX 0.32.5. Interactive masks compare logits directly.
                if (SIGMOID) {
                    float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
                    out[dst] = (z < 0.0f ? tail : 1.0f - tail) > 0.5f;
                } else {
                    out[dst] = T(z) > T(0);
                }
            """,
        ),
    )


def resize_binary(logits: mx.array, size: tuple[int, int], *, sigmoid: bool) -> mx.array:
    """Resize NCHW logits and apply the grounding or interactive binary decision.

    Grounding uses FP32 probabilities. Interactive prediction compares the
    resized logits at their original precision to zero.
    """
    height, width = size
    src_h, src_w = logits.shape[-2:]
    if min(height, width, src_h, src_w) < 1:
        raise ValueError("Mask grids must have positive height and width")
    if logits.size == 0:
        return mx.zeros((*logits.shape[:2], height, width), dtype=mx.bool_)
    block = mx.reshape(logits, (-1, src_h, src_w)).astype(mx.float32)
    iy, wy = upsample_weights_1d(src_h, height)
    ix, wx = upsample_weights_1d(src_w, width)
    return _binary_resize_kernel()(
        inputs=[block, iy, wy, ix, wx],
        template=[("SIGMOID", sigmoid), ("T", logits.dtype)],
        output_shapes=[(*logits.shape[:2], height, width)],
        output_dtypes=[mx.bool_],
        grid=(width, height, block.shape[0]),
        threadgroup=(min(width, 32), min(height, 8), 1),
    )[0]
