# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Mask-prediction head: pixel decoder, per-query mask predictor and semantic map.

Feature maps run NHWC inside the head; backbone levels come in NCHW and the
returned masks are ``(B, Q, H, W)`` and ``(B, 1, H, W)``. The encoder memory is
batch-first ``(B, H*W, C)``; the prompt is sequence-first ``(L, B, C)``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, cast

import mlx.core as mx
from mlx import nn

from sam3_mlx.mlx_runtime import evaluate_boundary
from sam3_mlx.model.bounded_cache import BoundedLRUCache, weak_method
from sam3_mlx.model.model_misc import MLP, MultiheadAttention, relu


class _EinsumRuntime(Protocol):
    def einsum(self, subscripts: str, *operands: mx.array) -> mx.array: ...


_einsum: Callable[..., mx.array] = cast(_EinsumRuntime, mx).einsum


class MaskPredictor(nn.Module):
    """Per-query mask logits as the dot product of a query embedding and each pixel embedding."""

    def __init__(self, hidden_dim: int, mask_dim: int) -> None:
        """Configure the query projection to ``mask_dim`` channels."""
        super().__init__()
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

    def __call__(self, obj_queries: mx.array, pixel_embed: mx.array) -> mx.array:
        """Return ``(B, Q, H, W)`` mask logits from ``(B, Q, C)`` and ``(B, H, W, mask_dim)``."""
        return _einsum("bqc,bhwc->bqhw", self.mask_embed(obj_queries), pixel_embed)


class PixelDecoder(nn.Module):
    """Top-down feature-pyramid decoder over NHWC levels.

    Starting from the lowest-resolution level, each step upsamples the running
    feature (nearest neighbor) to the next level's size, adds that level, then
    applies a 3x3 convolution, GroupNorm(8) and ReLU. Up to
    ``num_upsampling_stages`` steps are supported.
    """

    def __init__(self, hidden_dim: int, num_upsampling_stages: int) -> None:
        """Build one convolution and norm per upsampling stage."""
        super().__init__()
        self.conv_layers = [
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1)
            for _ in range(num_upsampling_stages)
        ]
        self.norms = [
            nn.GroupNorm(8, hidden_dim, pytorch_compatible=True)
            for _ in range(num_upsampling_stages)
        ]

    def __call__(self, feats: list[mx.array], *, staged: bool = False) -> mx.array:
        """Fuse NHWC levels (high to low res) into one NHWC map at the finest level's size.

        ``staged`` evaluates each level before the next is built; leave it off
        inside ``mx.compile``.
        """
        prev_fpn = feats[-1]
        for layer_idx, curr_fpn in enumerate(feats[-2::-1]):
            current_h, current_w = prev_fpn.shape[1:3]
            h, w = curr_fpn.shape[1:3]
            upsample = nn.Upsample(
                scale_factor=(h / current_h, w / current_w),
                mode="nearest",
                align_corners=False,
            )
            prev_fpn = self.conv_layers[layer_idx](curr_fpn + upsample(prev_fpn))
            norm = cast(Callable[[mx.array], mx.array], self.norms[layer_idx])
            prev_fpn = relu(norm(prev_fpn))
            if staged:
                evaluate_boundary(prev_fpn)
        return prev_fpn


class UniversalSegmentationHead(nn.Module):
    """Instance masks for the decoder queries plus a semantic-segmentation map.

    The encoder memory first cross-attends to the prompt (pre-norm,
    ``cross_attn_norm``), then replaces the lowest-resolution backbone level as
    pixel-decoder input. ``instance_seg_head`` turns the decoded pixels into the
    embeddings the mask predictor scores; ``semantic_seg_head`` gives one logit
    map per image.
    """

    def __init__(
        self,
        hidden_dim: int,
        pixel_decoder: PixelDecoder,
        cross_attend_prompt: MultiheadAttention,
    ) -> None:
        """Configure the mask predictor, prompt cross-attention and 1x1 output heads."""
        super().__init__()
        self.pixel_decoder = pixel_decoder
        self.mask_predictor = MaskPredictor(hidden_dim, mask_dim=hidden_dim)
        self.cross_attend_prompt = cross_attend_prompt
        self.cross_attn_norm = nn.LayerNorm(hidden_dim)
        self.semantic_seg_head = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.instance_seg_head = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)
        self.compile_inference = True
        self._compiled_forward: BoundedLRUCache[
            tuple[object, ...], Callable[..., dict[str, mx.array]]
        ] = BoundedLRUCache(maxsize=8)

    def clear_compiled(self) -> None:
        """Drop all cached ``mx.compile`` segmentation-head graphs."""
        self._compiled_forward.clear()

    def _forward_eager(
        self,
        obj_queries: mx.array,
        image_ids: mx.array,
        encoder_hidden_states: mx.array,
        prompt: mx.array,
        prompt_mask: mx.array,
        *backbone_feats: mx.array,
        staged: bool = False,
    ) -> dict[str, mx.array]:
        """Run the segmentation head; ``staged`` evaluates the pixel decoder level by level.

        The compiled path traces this function with ``staged`` off.
        """
        prompt = mx.transpose(prompt, (1, 0, 2))
        attended = self.cross_attend_prompt(
            self.cross_attn_norm(encoder_hidden_states),
            prompt,
            prompt,
            key_padding_mask=prompt_mask,
        )
        memory = attended + encoder_hidden_states

        feats = [mx.transpose(feat, (0, 2, 3, 1)) for feat in backbone_feats[:-1]]
        if backbone_feats[0].shape[0] > 1:
            feats = [feat[image_ids] for feat in feats]
        height, width = backbone_feats[-1].shape[-2:]
        feats.append(
            mx.reshape(memory[:, : height * width], (-1, height, width, memory.shape[-1]))
        )
        pixel_embed = self.pixel_decoder(feats, staged=staged)

        instance_embeds = self.instance_seg_head(pixel_embed)
        if staged:
            evaluate_boundary(instance_embeds)
        return {
            "pred_masks": self.mask_predictor(obj_queries[-1], instance_embeds),
            "semantic_seg": mx.transpose(
                self.semantic_seg_head(pixel_embed), (0, 3, 1, 2)
            ),
        }

    def __call__(
        self,
        backbone_feats: list[mx.array],
        obj_queries: mx.array,
        image_ids: mx.array,
        encoder_hidden_states: mx.array,
        prompt: mx.array,
        prompt_mask: mx.array,
        staged: bool = False,
    ) -> dict[str, mx.array]:
        """Predict instance masks for the last decoder layer and a semantic map.

        ``backbone_feats`` are NCHW levels from highest to lowest resolution;
        rows ``image_ids`` are taken when the backbone batch has more than one
        image. ``obj_queries`` is ``(L, B, Q, C)`` (decoder outputs per layer).
        ``encoder_hidden_states`` is the encoder memory ``(B, H*W, C)`` on the
        grid of the last backbone level, ``prompt`` the text tokens ``(L, B, C)``
        and ``prompt_mask`` ``(B, L)``, True at padding. ``staged`` applies to the
        uncompiled path only and lowers peak memory without changing the operations.

        Returns:
            ``pred_masks`` ``(B, Q, H, W)`` and ``semantic_seg`` ``(B, 1, H, W)``
            logits at the resolution of the first backbone level.
        """
        if not self.compile_inference:
            return self._forward_eager(
                obj_queries,
                image_ids,
                encoder_hidden_states,
                prompt,
                prompt_mask,
                *backbone_feats,
                staged=staged,
            )
        key = (
            tuple((feat.dtype, feat.shape) for feat in backbone_feats),
            obj_queries.dtype,
            obj_queries.shape,
            image_ids.dtype,
            image_ids.shape,
            encoder_hidden_states.dtype,
            encoder_hidden_states.shape,
            prompt.dtype,
            prompt.shape,
            prompt_mask.dtype,
            prompt_mask.shape,
        )
        compiled = self._compiled_forward.get(key)
        if compiled is None:
            compiled = mx.compile(weak_method(self, type(self)._forward_eager), inputs=self.state)
            self._compiled_forward[key] = compiled
        return compiled(
            obj_queries,
            image_ids,
            encoder_hidden_states,
            prompt,
            prompt_mask,
            *backbone_feats,
        )
