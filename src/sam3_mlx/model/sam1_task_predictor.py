# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""SAM 1-style interactive (point/box/mask) prediction on SAM 3 image features.

``Sam3Processor.set_image`` on a model built with ``enable_inst_interactivity=True``
stores the interactive neck's feature pyramid in its state; ``Sam3Image.predict_inst``
passes that pyramid and the original image size to
``SAM3InteractiveImagePredictor.predict``. Prompts are (x, y) points and
(x0, y0, x1, y1) boxes in original-image pixels. Feature maps are NCHW.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import mlx.core as mx
import numpy as np
from medmlx_core.hole_fill import small_components
from medmlx_core.typing import MlxRuntime
from mlx import nn

from sam3_mlx.mlx_runtime import scalar_int, to_numpy
from sam3_mlx.model.data_misc import interpolate, resize_binary
from sam3_mlx.model.prompt_state import prompt_values
from sam3_mlx.sam.mask_decoder import MaskDecoder
from sam3_mlx.sam.prompt_encoder import (
    EMBED_DIM,
    EMBEDDING_SIZE,
    INPUT_IMAGE_SIZE,
    PromptEncoder,
)

# Spatial sizes of the interactive pyramid for a 1008-pixel model input.
FEATURE_SIZES = tuple((EMBEDDING_SIZE * scale,) * 2 for scale in (4, 2, 1))
_MASK_THRESHOLD = 0.0
# Background regions of at most this many low-resolution pixels count as holes.
_MAX_HOLE_AREA = 256


class SAM3InteractiveImageModel(nn.Module):
    """Prompt encoder, mask decoder and no-memory embedding of the interactive head.

    Parameter names match the converted interactive checkpoint, where they sit
    under ``inst_interactive_predictor.model.``.
    """

    def __init__(self) -> None:
        """Create the head; checkpoint loading overwrites every parameter."""
        super().__init__()
        self.no_mem_embed = 0.02 * mx.random.normal((1, 1, EMBED_DIM))
        self.sam_prompt_encoder = PromptEncoder()
        self.sam_mask_decoder = MaskDecoder()


class SAM3InteractiveImagePredictor(nn.Module):
    """Predict masks from point, box and mask prompts on one encoded image.

    Prediction holds no per-image state: features and the original size are
    arguments of ``predict``.
    """

    def __init__(self) -> None:
        """Create the interactive head."""
        super().__init__()
        self.model = SAM3InteractiveImageModel()

    def predict(
        self,
        backbone_fpn: Sequence[mx.array],
        original_size: tuple[int, int],
        *,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        mask_input: np.ndarray | None = None,
        multimask_output: bool = True,
        return_logits: bool = False,
        normalize_coords: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict masks for one image from point, box and/or mask prompts.

        Args:
            backbone_fpn: The interactive neck's three NCHW levels for one image,
                sized 288, 144 and 72 for a 1008-pixel input, with the first two
                already projected by the mask decoder's ``conv_s0`` / ``conv_s1``
                (``Sam3Processor.set_image`` does this).
            original_size: ``(height, width)`` of the original image.
            point_coords: ``(N, 2)`` (x, y) points, or ``(B, N, 2)`` for ``B``
                prompt sets.
            point_labels: ``(N,)`` or ``(B, N)`` labels matching ``point_coords``.
                Use 1 for foreground, 0 for background and -1 for padding.
            box: ``(4,)`` box (x0, y0, x1, y1), or ``(B, 4)``.
            mask_input: Low-resolution mask logits ``(1, 288, 288)`` or
                ``(B, 1, 288, 288)``, typically from a previous call's third output.
                A single mask applies to every prompt set.
            multimask_output: Return three candidate masks instead of one.
            return_logits: Return mask logits instead of thresholded masks.
            normalize_coords: Coordinates are original-image pixels; with False
                they are fractions of the width and height in [0, 1].

        Returns:
            ``(masks, scores, low_res_logits)`` as float32 NumPy arrays: masks
            ``(C, H, W)`` at the original size (0/1 values, or logits with
            ``return_logits``), predicted IoU ``(C,)`` and low-resolution logits
            ``(C, 288, 288)`` clipped to [-32, 32], where ``C`` is 3 with
            ``multimask_output`` and 1 otherwise. Several prompt sets add a
            leading ``B`` axis.

        Raises:
            ValueError: Invalid feature geometry, misaligned prompt sets,
                malformed labels, or nonfinite prompts or predictions.
        """
        low_res_masks, scores = self.predict_low_res(
            backbone_fpn, original_size, point_coords=point_coords, point_labels=point_labels,
            box=box, mask_input=mask_input, multimask_output=multimask_output,
            normalize_coords=normalize_coords,
        )
        masks = postprocess_masks(low_res_masks, original_size, binary=not return_logits)
        return (
            _prediction_to_numpy(masks),
            _prediction_to_numpy(scores),
            _prediction_to_numpy(mx.clip(low_res_masks, -32.0, 32.0)),
        )

    def predict_low_res(
        self,
        backbone_fpn: Sequence[mx.array],
        original_size: tuple[int, int],
        *,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        box: np.ndarray | None = None,
        mask_input: np.ndarray | mx.array | None = None,
        multimask_output: bool = True,
        normalize_coords: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Decode prompts as in ``predict`` and keep the candidates on the model grid.

        Returns unclipped logits (B, C, 288, 288) and predicted IoU (B, C).
        Each mask is independent during hole filling and resizing, so a caller
        returning only one mask can select it before either operation. A prior
        mask can stay on the device as FP32 logits between edits.
        """
        if len(backbone_fpn) != 3 or [
            tuple(level.shape[-2:]) for level in backbone_fpn
        ] != list(FEATURE_SIZES):
            raise ValueError(
                "Interactive prediction needs the interactive neck's three levels "
                f"for a {INPUT_IMAGE_SIZE}-pixel input, sized {FEATURE_SIZES}; got "
                f"{[tuple(level.shape[-2:]) for level in backbone_fpn]}. Encode the "
                f"image with Sam3Processor(model, resolution={INPUT_IMAGE_SIZE})."
            )
        feat_s0, feat_s1, image_embed = backbone_fpn
        if any(level.ndim != 4 or level.shape[0] != 1 for level in backbone_fpn):
            raise ValueError("Interactive prediction takes NCHW features for one image.")
        if min(original_size) < 1:
            raise ValueError("Interactive prediction requires positive image dimensions.")
        model = self.model
        # SAM runs here without memory, so the no-memory embedding is added.
        image_embed = image_embed + mx.reshape(model.no_mem_embed, (1, -1, 1, 1))
        points = _prompt_points(
            point_coords, point_labels, box, original_size, normalize_coords
        )
        masks_prompt = None
        if mask_input is not None:
            if isinstance(mask_input, mx.array):
                if mask_input.dtype != mx.float32 or not scalar_int(
                    mx.all(mx.isfinite(mask_input))
                ):
                    raise ValueError("Device mask_input must contain finite float32 logits")
                logits = mask_input
            else:
                logits = mx.array(prompt_values(mask_input, "mask_input"), dtype=mx.float32)
            if logits.ndim == 3:
                logits = logits[None]
            if not logits.size or logits.shape[1:] != (1, *FEATURE_SIZES[0]):
                raise ValueError("mask_input must have shape (1, 288, 288) or (B, 1, 288, 288)")
            if points is not None and logits.shape[0] not in (1, points[0].shape[0]):
                raise ValueError("mask_input must have one mask or one per prompt set")
            masks_prompt = logits
        sparse_embeddings, dense_embeddings = model.sam_prompt_encoder(
            points, masks_prompt
        )
        low_res_masks, scores = model.sam_mask_decoder(
            image_embed,
            model.sam_prompt_encoder.get_dense_pe(),
            sparse_embeddings,
            dense_embeddings,
            (feat_s0, feat_s1),
            multimask_output,
        )
        # Thresholding masks and clipping refinement logits can hide a failed decode.
        if not scalar_int(mx.all(mx.isfinite(low_res_masks)) & mx.all(mx.isfinite(scores))):
            raise ValueError("SAM 3 returned non-finite interactive predictions")
        return low_res_masks, scores


def _prompt_points(
    point_coords: np.ndarray | None,
    point_labels: np.ndarray | None,
    box: np.ndarray | None,
    original_size: tuple[int, int],
    normalize_coords: bool,
) -> tuple[mx.array, mx.array] | None:
    """Return model-input point coordinates and labels, boxes first as corners 2 and 3."""

    def model_pixels(values: np.ndarray) -> mx.array:
        if not normalize_coords and ((values < 0).any() or (values > 1).any()):
            raise ValueError("Normalized prompt coordinates must be in [0, 1]")
        coords = mx.array(values, dtype=mx.float32)
        if normalize_coords:
            height, width = original_size
            coords = coords / mx.array([width, height], dtype=mx.float32)
        return coords * INPUT_IMAGE_SIZE

    points: tuple[mx.array, mx.array] | None = None
    if point_coords is None and point_labels is not None:
        raise ValueError("point_labels require point_coords")
    if point_coords is not None:
        if point_labels is None:
            raise ValueError("point_labels must be supplied with point_coords.")
        xy = prompt_values(point_coords, "point_coords")
        if xy.ndim not in (2, 3) or xy.shape[-1] != 2:
            raise ValueError("point_coords must have shape (N, 2) or (B, N, 2)")
        raw_labels = np.asarray(point_labels)
        if raw_labels.shape != xy.shape[:-1]:
            raise ValueError("point_labels must match point_coords with one label per point")
        if raw_labels.dtype.kind not in "biuf" or not np.isin(raw_labels, (-1, 0, 1)).all():
            raise ValueError("point_labels must be 0, 1 or -1 for padding")
        coords = model_pixels(xy)
        labels = mx.array(raw_labels, dtype=mx.int32)
        if coords.ndim == 2:
            coords, labels = coords[None], labels[None]
        points = (coords, labels)
    if box is not None:
        boxes = prompt_values(box, "box")
        if boxes.ndim not in (1, 2) or boxes.shape[-1] != 4:
            raise ValueError("box must have shape (4,) or (B, 4)")
        fp32 = boxes.astype(np.float32, copy=False)
        if (fp32[..., 2:] <= fp32[..., :2]).any():
            raise ValueError("box must have positive width and height")
        corners = model_pixels(boxes.reshape(-1, 2, 2))
        corner_labels = mx.broadcast_to(
            mx.array([[2, 3]], dtype=mx.int32), (corners.shape[0], 2)
        )
        if points is not None:
            if corners.shape[0] != points[0].shape[0]:
                raise ValueError("box and point_coords must have the same number of prompt sets")
            corners = mx.concat([corners, points[0]], axis=1)
            corner_labels = mx.concat([corner_labels, points[1]], axis=1)
        points = (corners, corner_labels)
    return points


def postprocess_masks(
    mask_logits: mx.array, original_size: tuple[int, int], *, binary: bool = False,
) -> mx.array:
    """Fill small holes in ``(B, C, h, w)`` mask logits and resize them to ``original_size``.

    Background regions (logit at most 0) of at most 256 low-resolution pixels,
    including those touching the border, are set to logit 10 before the
    bilinear resize. The binary path thresholds at zero during resizing.
    """
    is_hole = small_components(
        mask_logits <= _MASK_THRESHOLD, _MAX_HOLE_AREA, mx=cast(MlxRuntime, mx)
    )
    mask_logits = mx.where(is_hole, _MASK_THRESHOLD + 10.0, mask_logits)
    if binary:
        return resize_binary(mask_logits, original_size, sigmoid=False)
    return interpolate(mask_logits, size=original_size)


def _prediction_to_numpy(prediction: mx.array) -> np.ndarray:
    """Export float32 predictions and drop a singleton prompt-set axis."""
    if prediction.shape[0] == 1:
        prediction = prediction[0]
    return to_numpy(prediction.astype(mx.float32))
