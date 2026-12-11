"""MLX layer calls that preserve the official CUDA autocast boundaries."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import mlx.core as mx
from medmlx_core.precision_tiers import copy_layer, precision_layers
from mlx import nn

from sam3_mlx.attention_metal import HEAD_DIM as _NARROW_HEAD_DIM
from sam3_mlx.attention_metal import attention_head_dim_32

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime

_LAYERS = precision_layers(mx=cast("MlxRuntime", mx))
AutocastLinear = cast(type[nn.Linear], _LAYERS.linear)
AutocastConv2d = cast(type[nn.Conv2d], _LAYERS.conv2d)
AutocastConvTranspose2d = cast(type[nn.ConvTranspose2d], _LAYERS.conv_transpose2d)
Float32LayerNorm = cast(type[nn.LayerNorm], _LAYERS.layer_norm)
Float32GroupNorm = cast(type[nn.GroupNorm], _LAYERS.group_norm)
Float32GELU = cast(type[nn.GELU], _LAYERS.gelu)


def _array_call(operation: object, x: mx.array) -> mx.array:
    # These MLX calls have unannotated inputs but take and return one array.
    """Call an MLX unary layer with its array input and output contract."""
    return cast(Callable[[mx.array], mx.array], operation)(x)


class MultiHeadAttention(nn.MultiHeadAttention):
    """MLX attention with an explicit BF16 accumulation boundary."""

    def __call__(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        """Project attention inputs and apply the configured accumulation boundary."""
        queries = self.query_proj(queries)
        keys = self.key_proj(keys)
        values = self.value_proj(values)
        queries, keys, values = (
            mx.transpose(mx.reshape(x, (*x.shape[:-1], self.num_heads, -1)), (0, 2, 1, 3))
            for x in (queries, keys, values)
        )
        output = attention(
            queries, keys, values, scale=queries.shape[-1] ** -0.5, mask=mask
        )
        return self.out_proj(mx.transpose(output, (0, 2, 1, 3)).flatten(-2, -1))


def gelu(x: mx.array) -> mx.array:
    """Evaluate BF16 GELU in FP32, then cast back; other dtypes pass through."""
    value = x.astype(mx.float32) if x.dtype == mx.bfloat16 else x
    return _array_call(getattr(nn, "gelu"), value).astype(x.dtype)


def gelu_tanh(x: mx.array) -> mx.array:
    """The tanh GELU approximation used by the cuBLASLt epilogue."""
    return _array_call(getattr(nn, "gelu_approx"), x)


def attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    *,
    scale: float,
    mask: mx.array | None = None,
) -> mx.array:
    """Accumulate BF16 attention scores and additive bias in FP32.

    Unmasked 32-wide heads over more than ``_VECTOR_MAX_QUERY_LENGTH`` queries
    run ``attention_head_dim_32``, a fused FP32 kernel at the real head width;
    for the fusion encoder's 8 x 32-wide heads over 5184 tokens each
    self-attention takes 2.4 ms instead of 4.8 ms zero-padded. Other head dims
    below ``_FUSED_MIN_HEAD_DIM``, and masked 32-wide heads, are zero-padded to
    it for such queries; the output is sliced back. Zero lanes add nothing to
    ``q @ k.T`` and the caller's scale is kept, so this is the same attention
    evaluated by the fused kernel instead of MLX's unfused fallback, which
    materializes the full score matrix (MLX pads head dims 72 and 80 to 96 the
    same way).
    """
    dtype = query.dtype
    head_dim = query.shape[-1]
    if dtype == mx.bfloat16 and (
        head_dim < _FUSED_MIN_HEAD_DIM or query.shape[-2] <= _VECTOR_MAX_QUERY_LENGTH
    ):
        query, key, value = (x.astype(mx.float32) for x in (query, key, value))
        if mask is not None and mask.dtype != mx.bool_:
            mask = mask.astype(mx.float32)
    elif mask is not None and mask.dtype != mx.bool_ and mask.dtype != dtype:
        mask = mask.astype(dtype)
    if (
        mask is None
        and query.dtype == mx.float32
        and head_dim == _NARROW_HEAD_DIM
        and value.shape[-1] == _NARROW_HEAD_DIM
        and query.shape[-2] > _VECTOR_MAX_QUERY_LENGTH
        and query.shape[:2] == key.shape[:2] == value.shape[:2]
    ):
        return attention_head_dim_32(query, key, value, scale=scale).astype(dtype)
    if (
        head_dim < _FUSED_MIN_HEAD_DIM
        and head_dim == value.shape[-1]
        and query.shape[-2] > _VECTOR_MAX_QUERY_LENGTH
    ):
        padding = [(0, 0)] * (query.ndim - 1) + [(0, _FUSED_MIN_HEAD_DIM - head_dim)]
        query, key, value = (mx.pad(x, padding) for x in (query, key, value))
        output = mx.fast.scaled_dot_product_attention(
            query, key, value, scale=scale, mask=mask
        )[..., :head_dim]
        return output.astype(dtype)
    return mx.fast.scaled_dot_product_attention(
        query, key, value, scale=scale, mask=mask
    ).astype(dtype)


# MLX 0.32.5's fused full-attention kernel starts at head dim 64; its vector
# kernel serves queries of at most 8 tokens.
_FUSED_MIN_HEAD_DIM = 64
_VECTOR_MAX_QUERY_LENGTH = 8

__all__ = [
    "AutocastConv2d",
    "AutocastConvTranspose2d",
    "AutocastLinear",
    "Float32GELU",
    "Float32GroupNorm",
    "Float32LayerNorm",
    "MultiHeadAttention",
    "attention",
    "copy_layer",
    "gelu",
    "gelu_tanh",
]
