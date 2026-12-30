# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Image-prompt processor: preprocessing, prompt state and result post-processing.

``Sam3Processor`` resizes 8-bit images to a square ``resolution`` x ``resolution``
grid (without keeping the aspect ratio) on Metal with the TorchVision-parity
FP32 bilinear resize, converts them to RGB float32 CHW and normalizes with mean
0.5 and std 0.5 (values in [-1, 1]). Prompt boxes are normalized (cx, cy, w, h)
and points normalized (x, y), both in [0, 1] relative to the original image.
Predicted boxes are returned as (x0, y0, x1, y1) in original image pixels.
"""

import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from numbers import Integral
from typing import Literal, Protocol, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
from medmlx_core.typing import ArrayLayer, MetalKernel
from PIL import Image

from sam3_mlx.mlx_runtime import evaluate_boundary, scalar_int
from sam3_mlx.model.bounded_cache import BoundedLRUCache
from sam3_mlx.model.box_ops import box_cxcywh_to_xyxy
from sam3_mlx.model.data_misc import FindStage, interpolate, resize_binary, upsample_weights_1d
from sam3_mlx.model.geometry_encoders import Prompt
from sam3_mlx.model.io_utils import EIGHT_BIT_HINT, open_rgb_image, reject_high_bit_depth
from sam3_mlx.model.prompt_state import (
    PointInput,
    PointLabels,
    ProcessorState,
    fresh_prompt_state,
    prompt_values,
    validate_threshold,
)
from sam3_mlx.model.sam3_image import RawPrediction
from sam3_mlx.precision import cast_visual_input, model_precision
from sam3_mlx.resolutions import DEFAULT_IMAGE_RESOLUTION, PATCH_SIZE

DEFAULT_TEXT_CACHE_SIZE = 8
type IndexArray = npt.NDArray[np.int64]
type WeightArray = npt.NDArray[np.float32]
type ResizeWeights = tuple[IndexArray, WeightArray]
type ImageSource = str | os.PathLike[str] | Image.Image | npt.NDArray[np.generic]


def _score_keep_indices(scores: mx.array, threshold: float) -> mx.array:
    """Return ascending query indices whose scores strictly exceed the threshold."""
    keep = scores > threshold
    # MLX has no boolean indexing/nonzero yet. Sync only the scalar count, then
    # build the ordered variable-length index vector on device.
    keep_count = scalar_int(mx.sum(keep))
    if keep_count == 0:
        return mx.array([], dtype=mx.int64)
    positions = mx.arange(keep.shape[0], dtype=mx.int64)
    sentinel = mx.array(keep.shape[0], dtype=mx.int64)
    return mx.sort(mx.where(keep, positions, sentinel))[:keep_count]


def _presence_weighted_scores(outputs: RawPrediction) -> mx.array:
    """Multiply sigmoid query and image-presence scores, returning ``(B, Q)`` float32."""
    out_logits = outputs["pred_logits"]
    presence_logit = outputs["presence_logit_dec"]
    if out_logits.dtype != mx.bfloat16:
        out_logits = out_logits.astype(mx.float32)
        presence_logit = presence_logit.astype(mx.float32)
    # BF16 probabilities are rounded to BF16 before thresholding, as upstream.
    out_probs = mx.sigmoid(out_logits.astype(mx.float32)).astype(out_logits.dtype)
    presence_score = mx.sigmoid(presence_logit.astype(mx.float32)).astype(presence_logit.dtype)
    return (out_probs * presence_score[:, None]).squeeze(-1).astype(mx.float32)


def _boxes_to_original_xyxy(out_bbox: mx.array, img_h: int, img_w: int) -> mx.array:
    """Scale normalized center-format boxes to original-image pixel XYXY coordinates."""
    boxes = box_cxcywh_to_xyxy(out_bbox.astype(mx.float32))
    scale_fct = mx.array([img_w, img_h, img_w, img_h], dtype=mx.float32)
    return boxes * scale_fct[None, :]


def _upsample_spatial(array: mx.array, img_h: int, img_w: int) -> mx.array:
    """Bilinearly resize spatial arrays to the requested image dimensions."""
    return interpolate(array, size=(img_h, img_w))


@dataclass(frozen=True, slots=True)
class MaskBatches:
    """Original-resolution masks in query order, resized only as they are consumed.

    The FP32 payload limit applies per group. A single mask is the minimum,
    even if the original image is larger than the limit.
    """

    logits: mx.array
    height: int
    width: int
    batch_bytes: int

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape on disk after removing the singleton mask channel."""
        return self.logits.shape[0], self.height, self.width

    @property
    def batch_size(self) -> int:
        """Maximum number of masks to resize together."""
        return max(1, self.batch_bytes // (4 * self.height * self.width))

    def _blocks(self) -> Iterator[mx.array]:
        """Slice the retained queries before expanding them to the input image size."""
        count, in_h, in_w = self.logits.shape
        if count == 0:
            return
        if min(in_h, in_w, self.height, self.width) < 1:
            raise ValueError("Mask grids must have positive height and width")
        for start in range(0, count, self.batch_size):
            yield self.logits[start : start + self.batch_size, None]

    def __iter__(self) -> Iterator[mx.array]:
        """Yield Boolean (N, 1, H, W) blocks with upstream FP32 sigmoid rounding."""
        for block in self._blocks():
            yield resize_binary(block, (self.height, self.width), sigmoid=True)

    def iter_probabilities(self) -> Iterator[mx.array]:
        """Yield FP32 (N, 1, H, W) mask probabilities in detection order.

        Resize logits before applying sigmoid, matching the Boolean mask
        decision. Each block uses the same grouping as iteration over masks.
        No detections yield no blocks. Consume one block at a time to avoid
        retaining a full-resolution float mask for every detection.
        """
        for block in self._blocks():
            # A named intermediate would keep full-size logits alive across yield.
            yield mx.sigmoid(_upsample_spatial(block.astype(mx.float32), self.height, self.width))

    def dense(self) -> mx.array:
        """Assemble the complete Boolean tensor requested by ``Sam3Processor.predict``."""
        count, height, width = self.shape
        if count == 0:
            return mx.zeros((0, 1, height, width), dtype=mx.bool_)
        if count <= self.batch_size:
            return next(iter(self))
        blocks: list[mx.array] = []
        for block in self:
            evaluate_boundary(block)
            blocks.append(block)
        return mx.concat(blocks, axis=0)


@dataclass(frozen=True, slots=True)
class ImageDetections:
    """Filtered pixel XYXY boxes, scores and mask batches for one input image."""

    boxes: mx.array
    scores: mx.array
    masks: MaskBatches
    semantic_logits: mx.array


def _validate_processor_resolution(resolution: object) -> int:
    """Require a positive integer resolution divisible by the model patch size."""
    if isinstance(resolution, bool) or not isinstance(resolution, Integral):
        raise ValueError(
            "Processor resolution must be a positive integer multiple of "
            f"{PATCH_SIZE}, got {resolution!r}."
        )
    resolution = int(resolution)
    if resolution <= 0 or resolution % PATCH_SIZE != 0:
        raise ValueError(
            "Processor resolution must be a positive integer multiple of "
            f"{PATCH_SIZE}, got {resolution}."
        )
    return resolution


def _readonly_array[DTypeT: np.generic](
    value: npt.NDArray[DTypeT],
) -> npt.NDArray[DTypeT]:
    """Mark a cached NumPy array read-only and return it."""
    value.setflags(write=False)
    return value


@lru_cache(maxsize=128)
def _resize_weights_1d(in_size: int, out_size: int) -> ResizeWeights:
    """Cache immutable packed antialias indices and FP32 weights for one resize axis."""
    if in_size < 1 or out_size < 1:
        raise ValueError(
            f"Resize dimensions must be positive; got in_size={in_size}, out_size={out_size}."
        )
    scale = np.float32(in_size / out_size)
    support = max(scale, np.float32(1.0))
    invscale = np.float32(1.0 / float(scale)) if scale >= 1 else np.float32(1.0)
    out_indices = np.arange(out_size, dtype=np.float64)
    centers = ((out_indices + 0.5) * float(scale)).astype(np.float32)
    # ATen computes the support edges in FP32 before adding the double 0.5.
    # Widening earlier can include an extra source pixel at a rounding boundary.
    starts = np.maximum(
        np.trunc((centers - support).astype(np.float64) + 0.5).astype(np.int64), 0
    )
    stops = np.minimum(
        np.trunc((centers + support).astype(np.float64) + 0.5).astype(np.int64),
        in_size,
    )
    counts = stops - starts
    taps = int(np.max(counts))
    tap_offsets = np.arange(taps, dtype=np.int64)[None, :]
    valid = tap_offsets < counts[:, None]
    packed_indices = np.where(valid, starts[:, None] + tap_offsets, 0)
    offsets = (packed_indices - centers[:, None]).astype(np.float32)
    distances = ((offsets.astype(np.float64) + 0.5) * float(invscale)).astype(np.float32)
    weights = np.maximum(np.float32(1.0) - np.abs(distances), np.float32(0.0))
    weights = np.where(valid, weights, np.float32(0.0))
    total = np.zeros((out_size,), dtype=np.float32)
    for tap in range(taps):
        total = (total + weights[:, tap]).astype(np.float32)
    coefficients = (weights / total[:, None]).astype(np.float32)
    return _readonly_array(packed_indices), _readonly_array(coefficients)


@lru_cache(maxsize=128)
def _antialias_weights_1d_mx(in_size: int, out_size: int) -> tuple[mx.array, mx.array]:
    """Cache packed antialias indices (int32) and weights (float32) on device."""
    packed_indices, coefficients = _resize_weights_1d(in_size, out_size)
    indices_mx = mx.array(packed_indices.astype(np.int32), dtype=mx.int32)
    coeffs_mx = mx.array(coefficients, dtype=mx.float32)
    evaluate_boundary(indices_mx, coeffs_mx)
    return indices_mx, coeffs_mx


_HORIZ_RESIZE_SOURCE = r"""
    uint x_out = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    int out_w = idx_shape[0];
    int taps = idx_shape[1];
    if ((int)x_out >= out_w || (int)y >= src_shape[0]) return;
    int in_w = src_shape[1];
    size_t row_off = size_t(y) * in_w * 3;
    size_t param_off = size_t(x_out) * taps;
    size_t i0 = row_off + size_t(idx[param_off]) * 3;
    float w0 = w[param_off];
    float3 acc = float3(float(src[i0]), float(src[i0 + 1]), float(src[i0 + 2])) * w0;
    for (int t = 1; t < taps; ++t) {
        size_t ix = row_off + size_t(idx[param_off + t]) * 3;
        float wt = w[param_off + t];
        float3 p = float3(float(src[ix]), float(src[ix + 1]), float(src[ix + 2]));
        acc = metal::fma(p, wt, acc);
    }
    size_t out_off = (size_t(y) * out_w + x_out) * 3;
    out[out_off] = acc.x;
    out[out_off + 1] = acc.y;
    out[out_off + 2] = acc.z;
"""

_VERT_RESIZE_SOURCE = r"""
    uint x = thread_position_in_grid.x;
    uint y_out = thread_position_in_grid.y;
    int out_w = src_shape[1];
    int out_h = idx_shape[0];
    int taps = idx_shape[1];
    if ((int)x >= out_w || (int)y_out >= out_h) return;
    size_t param_off = size_t(y_out) * taps;
    size_t stride_y = size_t(out_w) * 3;
    size_t x3 = size_t(x) * 3;
    size_t p0 = size_t(idx[param_off]) * stride_y + x3;
    float w0 = w[param_off];
    float3 acc = float3(src[p0], src[p0 + 1], src[p0 + 2]) * w0;
    for (int t = 1; t < taps; ++t) {
        size_t pt = size_t(idx[param_off + t]) * stride_y + x3;
        float wt = w[param_off + t];
        acc = metal::fma(float3(src[pt], src[pt + 1], src[pt + 2]), wt, acc);
    }
    acc = clamp(metal::rint(acc), 0.0f, 255.0f);
    size_t out_off = (size_t(y_out) * out_w + x) * 3;
    out[out_off] = uchar(acc.x);
    out[out_off + 1] = uchar(acc.y);
    out[out_off + 2] = uchar(acc.z);
"""


@lru_cache(maxsize=1)
def _horiz_resize_kernel() -> MetalKernel:
    """Construct or retrieve the horizontal RGB separable resize Metal kernel."""
    return cast(
        MetalKernel,
        mx.fast.metal_kernel(
            name="sam3_resize_horiz_rgb",
            input_names=["src", "idx", "w"],
            output_names=["out"],
            source=_HORIZ_RESIZE_SOURCE,
        ),
    )


@lru_cache(maxsize=1)
def _vert_resize_kernel() -> MetalKernel:
    """Construct or retrieve the vertical RGB separable resize Metal kernel."""
    return cast(
        MetalKernel,
        mx.fast.metal_kernel(
            name="sam3_resize_vert_rgb",
            input_names=["src", "idx", "w"],
            output_names=["out"],
            source=_VERT_RESIZE_SOURCE,
        ),
    )


def _resize_uint8_bilinear_mx(
    image: mx.array,
    size: tuple[int, int],
) -> mx.array:
    """Resize HWC uint8 RGB on Metal with FP32 FMA parity and uint8 rounding."""
    out_h, out_w = size
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Torchvision-style resize expects an RGB image array.")
    in_h, in_w, _ = image.shape
    if in_h < 1 or in_w < 1 or out_h < 1 or out_w < 1:
        raise ValueError(
            f"Resize dimensions must be positive; got {(in_h, in_w)} -> {size}."
        )
    if (in_h, in_w) == (out_h, out_w):
        return image
    if out_h >= in_h and out_w >= in_w:
        ix, wx = upsample_weights_1d(in_w, out_w)
        iy, wy = upsample_weights_1d(in_h, out_h)
    else:
        ix, wx = _antialias_weights_1d_mx(in_w, out_w)
        iy, wy = _antialias_weights_1d_mx(in_h, out_h)
    tmp = _horiz_resize_kernel()(
        inputs=[image, ix, wx],
        output_shapes=[(in_h, out_w, 3)],
        output_dtypes=[mx.float32],
        grid=(out_w, in_h, 1),
        threadgroup=(min(out_w, 32), min(in_h, 8), 1),
    )[0]
    return _vert_resize_kernel()(
        inputs=[tmp, iy, wy],
        output_shapes=[(out_h, out_w, 3)],
        output_dtypes=[mx.uint8],
        grid=(out_w, out_h, 1),
        threadgroup=(min(out_w, 32), min(out_h, 8), 1),
    )[0]


def _preprocess_rgb(image: Image.Image, resolution: int) -> mx.array:
    """Resize and normalize an 8-bit RGB PIL image to ``(3, resolution, resolution)``."""
    img_mx = _resize_uint8_bilinear_mx(
        mx.array(np.ascontiguousarray(image, dtype=np.uint8), dtype=mx.uint8),
        (resolution, resolution),
    )
    # ToDtype scales by the FP32 reciprocal; division changes BF16 rounding at 127.
    img_f = img_mx.astype(mx.float32) * (1.0 / 255.0)  # [H, W, C]
    img_f = (img_f - 0.5) / 0.5
    return mx.transpose(img_f, (2, 0, 1))  # [H, W, C] -> [C, H, W]


def transform(image: ImageSource, resolution: object) -> mx.array:
    """Preprocess one image: ``(3, resolution, resolution)`` float32 in [-1, 1].

    The image is converted to 8-bit RGB, resized on Metal with FP32 bilinear
    interpolation (antialiased when shrinking and rounded to uint8 after
    resizing), scaled by 1/255 and normalized with mean 0.5 and std 0.5.
    Newer TorchVision versions may use a different native uint8 resize kernel.

    Raises:
        ValueError: For an invalid ``resolution`` or an unsupported image (see
            ``Sam3Processor.set_image``).
    """
    return _preprocess_rgb(
        _as_pil_rgb_image(image), _validate_processor_resolution(resolution)
    )


def _numpy_to_uint8(array: npt.NDArray[np.generic]) -> npt.NDArray[np.uint8]:
    """Validate an HxW or HxWxC array and convert it to uint8 without clipping data."""
    if array.ndim not in (2, 3):
        raise ValueError("Image NumPy arrays must have shape HxW or HxWxC.")
    if array.ndim == 3 and array.shape[-1] not in (1, 3, 4):
        raise ValueError("Image NumPy arrays must have 1, 3, or 4 channels.")
    is_integer = np.issubdtype(array.dtype, np.integer)
    if not (is_integer or np.issubdtype(array.dtype, np.floating)):
        raise TypeError("Image NumPy arrays must have an integer or floating dtype.")
    values = cast(npt.NDArray[np.integer | np.floating], array)
    if not np.isfinite(values).all():
        raise ValueError("Image NumPy arrays must contain only finite values.")
    if values.size:
        low, high = float(values.min()), float(values.max())
        if not is_integer and low >= 0.0 and high <= 1.0:
            # Upstream's float path, v2.ToDtype(torch.uint8, scale=True), multiplies
            # by 255 + 1 - 1e-3 in the input dtype and truncates, so 0.999 maps to 255
            # rather than 254. Narrower floats scale in float32, where the factor
            # stays below 256.
            wide = np.float64 if values.dtype == np.float64 else np.float32
            values = values.astype(wide) * wide(255.0 + 1.0 - 1e-3)
        elif low < 0.0 or high > 255.0:
            raise ValueError(
                f"Image NumPy array values span [{low:g}, {high:g}], outside the "
                f"8-bit range [0, 255]; {EIGHT_BIT_HINT}."
            )
    return values.astype(np.uint8)


def _as_pil_rgb_image(image: object) -> Image.Image:
    """Load a path, PIL image or NumPy array as an 8-bit PIL RGB image.

    Floating NumPy arrays whose values all lie in [0, 1] are converted as
    TorchVision's ``ToDtype(torch.uint8, scale=True)`` does.
    Pillow modes ``I``, ``I;16*`` and ``F`` and arrays with values outside
    [0, 255] are rejected rather than clipped.
    """
    if isinstance(image, Image.Image):
        reject_high_bit_depth(image, source="The image")
        return image if image.mode == "RGB" else image.convert("RGB")
    if isinstance(image, (str, os.PathLike)):
        return open_rgb_image(os.fspath(image))
    if isinstance(image, np.ndarray):
        array = _numpy_to_uint8(cast(npt.NDArray[np.generic], image))
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[:, :, 0]
        return Image.fromarray(array).convert("RGB")
    raise ValueError("Image must be a filesystem path, PIL image, or NumPy array.")


_DETECTION_KEYS = ("boxes", "masks", "semantic_seg", "scores")
_IMAGE_STATE_KEYS = (
    "geometric_prompt",
    *_DETECTION_KEYS,
    "original_height",
    "original_width",
    "original_heights",
    "original_widths",
)


def _batch_original_sizes(state: ProcessorState) -> list[tuple[int, int]] | None:
    """Pair the per-image original heights and widths of a batch state, or return None."""
    if "original_heights" not in state:
        return None
    heights = cast(list[int], state["original_heights"])
    widths = cast(list[int], state["original_widths"])
    return list(zip(heights, widths, strict=True))


def _image_count(state: ProcessorState) -> int:
    """Return the number of images encoded in a single-image or batch state."""
    sizes = _batch_original_sizes(state)
    return 1 if sizes is None else len(sizes)


def _prompt_edit(state: ProcessorState) -> ProcessorState:
    """Copy only the fields a prompt edit can change, preserving caller metadata."""
    edit = fresh_prompt_state(state)
    for key in _DETECTION_KEYS:
        edit.pop(key, None)
    # Prompt.append_* assigns new arrays, so sharing the old arrays is safe.
    edit["geometric_prompt"] = (
        replace(cast(Prompt, state["geometric_prompt"]))
        if "geometric_prompt" in state else Prompt.empty(_image_count(state))
    )
    return edit


def _parse_prompt(
    coordinates: PointInput, label: PointLabels, width: int
) -> tuple[mx.array, mx.array]:
    """Prepare one box or a set of clicks for broadcasting over the image batch."""
    values = prompt_values(coordinates, "Prompt coordinates")
    if values.shape == (width,):
        values = values[None, :]
    elif width != 2 or values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"Each prompt must have {width} coordinates.")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Prompt coordinates must be finite and normalized to [0, 1].")
    values = values.astype(np.float32, copy=False)
    if width == 4 and np.any(values[:, 2:] <= 0):
        raise ValueError("Prompt boxes must have positive width and height.")
    labels = np.asarray(label)
    if labels.dtype != np.bool_ or (width == 4 and labels.ndim != 0):
        raise TypeError("Prompt labels must be positive/negative booleans.")
    if labels.ndim > 0 and labels.shape != (len(values),):
        raise ValueError("Provide one label per point or one boolean for all points.")
    return mx.array(values[:, None, :]), mx.array(labels.reshape(-1, 1))


def normalize_text_prompt_key(prompt: object) -> str:
    """Return the exact whitespace-normalized cache key for one prompt."""

    if not isinstance(prompt, str):
        raise TypeError("Text prompt must be a string.")
    return " ".join(prompt.split())


def _validate_text_cache_size(value: object) -> int:
    """Require a nonnegative, non-boolean integer cache capacity."""
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError("text_cache_size must be a non-negative integer.")
    return int(value)


class _MaskDecoder(Protocol):
    conv_s0: ArrayLayer
    conv_s1: ArrayLayer


class _InteractiveModel(Protocol):
    sam_mask_decoder: _MaskDecoder


class _InteractivePredictor(Protocol):
    model: _InteractiveModel


class _ProcessorBackbone(Protocol):
    def forward_image(self, samples: mx.array, /) -> Mapping[str, object]:
        """Encode an NCHW image batch into backbone features."""
        ...

    def forward_text(self, captions: list[str], /) -> Mapping[str, mx.array]:
        """Encode text prompts into ``language_*`` features."""
        ...


class ProcessorModel(Protocol):
    """Image-model operations required by the prompt processor."""

    @property
    def backbone(self) -> _ProcessorBackbone:
        """Return the image and text backbone."""
        ...

    @property
    def inst_interactive_predictor(self) -> object | None:
        """Return the optional interactive predictor."""
        ...

    def predict_raw(
        self,
        backbone_out: Mapping[str, object],
        find_input: FindStage,
        geometric_prompt: Prompt,
    ) -> RawPrediction:
        """Run grounding from image, text and geometry inputs."""
        ...


class Sam3Processor:
    """Stateful helper that runs the SAM 3 image model from images and prompts.

    Usage: ``set_image`` (or ``set_image_batch``) returns a state dictionary; add a
    text prompt with ``set_text_prompt`` and/or geometric prompts with
    ``add_geometric_prompt`` / ``add_point_prompt``; each prompt call runs
    ``predict`` unless ``run_grounding=False``. When replacing an image in a
    previously returned state, the previous image, prompts, and results remain
    available if preprocessing, encoding, evaluation, or interactive preparation
    fails. A successful replacement updates the same dictionary and clears its
    previous prompts and results.

    Result keys written into the state by ``predict``, for a single image: ``boxes``
    ``(K, 4)`` xyxy in original-image pixels, ``scores`` ``(K,)``, ``masks`` ``(K, 1,
    H, W)`` bool at the original size, and ``semantic_seg`` ``(1, 1, H, W)``
    logits when the model produces it. For a batch state each of these is a list
    with one entry per image. Detections are kept when the product of the query
    probability and the image presence probability is strictly above
    ``confidence_threshold``.

    Args:
        model: The SAM 3 image model.
        resolution: Square input size in pixels; a positive multiple of the patch
            size.
        confidence_threshold: Score threshold in [0, 1].
        text_cache_size: Number of text-encoder outputs to cache by normalized
            prompt; 0 disables caching.
        mask_batch_bytes: FP32 resized-mask payload per group; one mask is the
            minimum group even when it exceeds this budget.
    """

    def __init__(
        self,
        model: ProcessorModel,
        resolution: object = DEFAULT_IMAGE_RESOLUTION,
        confidence_threshold: float = 0.5,
        text_cache_size: object = DEFAULT_TEXT_CACHE_SIZE,
        mask_batch_bytes: object = 64 * 1024**2,
    ) -> None:
        """Validate the resolution, threshold and text-cache settings."""
        cache_size = _validate_text_cache_size(text_cache_size)
        if (
            isinstance(mask_batch_bytes, bool)
            or not isinstance(mask_batch_bytes, int)
            or mask_batch_bytes < 1
        ):
            raise ValueError("mask_batch_bytes must be a positive integer")
        self.model = model
        self.resolution = _validate_processor_resolution(resolution)
        self.confidence_threshold = confidence_threshold
        self.mask_batch_bytes = mask_batch_bytes
        self._text_cache: BoundedLRUCache[str, Mapping[str, mx.array]] | None = (
            None if cache_size == 0 else BoundedLRUCache(cache_size)
        )

    @property
    def confidence_threshold(self) -> float:
        """Detections must score strictly above this value."""
        return self._confidence_threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        self._confidence_threshold = validate_threshold(value)

    def _text_outputs_for_prompt(self, prompt: str) -> Mapping[str, mx.array]:
        """Return the prompt's text features, reusing the bounded cache by normalized prompt."""
        key = normalize_text_prompt_key(prompt)
        if not key:
            raise ValueError("Text prompt must contain non-whitespace characters.")
        cache = self._text_cache
        if cache is None:
            return self.model.backbone.forward_text([key])
        cached = cache.get(key)
        if cached is None:
            cached = self.model.backbone.forward_text([key])
            cache[key] = cached
        return cached

    def _patch_interactive_backbone_features(
        self, backbone_out: Mapping[str, object]
    ) -> None:
        """Apply interactive decoder projections to cached feature pyramid levels."""
        inst_interactivity_en = self.model.inst_interactive_predictor is not None
        if not inst_interactivity_en or "sam2_backbone_out" not in backbone_out:
            return
        predictor = cast(_InteractivePredictor, self.model.inst_interactive_predictor)
        sam2_backbone_out = cast(
            Mapping[Literal["backbone_fpn"], list[mx.array]],
            backbone_out["sam2_backbone_out"],
        )
        backbone_fpn = sam2_backbone_out["backbone_fpn"]
        backbone_fpn[0] = predictor.model.sam_mask_decoder.conv_s0(backbone_fpn[0])
        backbone_fpn[1] = predictor.model.sam_mask_decoder.conv_s1(backbone_fpn[1])

    def _replace_image_state(
        self,
        image_batch: mx.array,
        *,
        new_state: ProcessorState,
        state: ProcessorState | None,
    ) -> ProcessorState:
        """Encode and evaluate ``image_batch`` before replacing image-dependent state."""
        backbone_out = dict(
            self.model.backbone.forward_image(
                cast_visual_input(image_batch, model_precision(self.model))
            )
        )
        new_state["backbone_out"] = backbone_out
        evaluate_boundary(new_state)
        self._patch_interactive_backbone_features(backbone_out)
        if state is None:
            return new_state
        for key in _IMAGE_STATE_KEYS:
            state.pop(key, None)
        state.update(new_state)
        return state

    def set_image(
        self,
        image: ImageSource,
        state: ProcessorState | None = None,
    ) -> ProcessorState:
        """Encode one 8-bit image: a path, PIL image or NumPy array.

        A passed ``state`` is reused after dropping its previous prompts and results.
        The original image size is stored for rescaling boxes and masks. The
        backbone features are evaluated before the state is replaced; with an
        interactive predictor, its feature projections are then added lazily.
        Floating NumPy arrays whose values all lie in [0, 1] are converted as
        TorchVision's ``ToDtype(torch.uint8, scale=True)`` does.

        Raises:
            ValueError: For Pillow modes ``I``, ``I;16*`` or ``F``, or NumPy
                arrays with values outside [0, 255]: convert such images to 8-bit
                first (for example, window a CT scan). Also for unsupported array
                layouts, non-finite values or input types.
            TypeError: For NumPy arrays that are neither integer nor floating.
        """
        pil_image = _as_pil_rgb_image(image)
        return self._replace_image_state(
            _preprocess_rgb(pil_image, self.resolution)[None],
            new_state={
                "original_height": pil_image.height,
                "original_width": pil_image.width,
            },
            state=state,
        )

    def set_image_batch(
        self,
        images: Sequence[ImageSource],
        state: ProcessorState | None = None,
    ) -> ProcessorState:
        """Encode a nonempty list of images, each accepted as in ``set_image``.

        Each image's original size is retained for its own output coordinates.
        A supplied state is reused after its previous prompts and results are cleared.
        """
        if isinstance(images, str) or len(images) == 0:
            raise ValueError(
                "Images must be a nonempty list of filesystem paths, PIL images, "
                "or NumPy arrays."
            )
        pil_images = [_as_pil_rgb_image(image) for image in images]
        return self._replace_image_state(
            mx.stack(
                [_preprocess_rgb(image, self.resolution) for image in pil_images],
                axis=0,
            ),
            new_state={
                "original_heights": [image.height for image in pil_images],
                "original_widths": [image.width for image in pil_images],
            },
            state=state,
        )

    def _apply_prompt(
        self, state: ProcessorState, edit: ProcessorState, run_grounding: bool,
    ) -> ProcessorState:
        """Commit a prediction only on success. A deferred edit has no detections yet."""
        if run_grounding:
            self.predict(edit)
        state.clear()
        state.update(edit)
        return state

    def reset_all_prompts(self, state: ProcessorState) -> ProcessorState:
        """Clear text, geometry and detections in place, keeping the encoded images.

        Use this before an independent prompt on the same image or batch.
        Caller metadata and the processor's text cache survive the reset.
        """
        if "backbone_out" not in state:
            raise ValueError("Set an image before resetting prompts.")
        edit = fresh_prompt_state(state)
        backbone = cast(ProcessorState, edit["backbone_out"])
        for key in ("language_features", "language_mask"):
            backbone.pop(key, None)
        for key in ("geometric_prompt", *_DETECTION_KEYS):
            edit.pop(key, None)
        return self._apply_prompt(state, edit, False)

    def set_text_prompt(
        self,
        prompt: str,
        state: ProcessorState,
        *,
        run_grounding: bool = True,
    ) -> ProcessorState:
        """Set the text prompt for the image(s) in ``state`` and, by default, run ``predict``.

        A deferred edit clears previous detections. If prediction fails the
        previous prompt and detections remain available. Raises ``ValueError``
        for a blank prompt or missing image.
        """
        if "backbone_out" not in state:
            raise ValueError("You must call set_image before set_text_prompt")

        language = self._text_outputs_for_prompt(prompt)
        edit = _prompt_edit(state)
        cast(ProcessorState, edit["backbone_out"]).update(language)
        return self._apply_prompt(state, edit, run_grounding)

    def _add_geometry(
        self,
        kind: Literal["box", "point"],
        coordinates: PointInput,
        label: PointLabels,
        state: ProcessorState,
        run_grounding: bool,
    ) -> ProcessorState:
        """Append geometry for every image and optionally run ``predict``."""
        if "backbone_out" not in state:
            method = "add_geometric_prompt" if kind == "box" else "add_point_prompt"
            raise ValueError(f"You must call set_image before {method}")
        width = 4 if kind == "box" else 2
        values, labels = _parse_prompt(coordinates, label, width)
        batch_size = _image_count(state)
        edit = _prompt_edit(state)
        backbone_out = cast(ProcessorState, edit["backbone_out"])
        if "language_features" not in backbone_out:
            # Geometry-only prompts use the text prompt "visual".
            backbone_out.update(self._text_outputs_for_prompt("visual"))
        geometric_prompt = cast(Prompt, edit["geometric_prompt"])
        values = mx.broadcast_to(values, (values.shape[0], batch_size, width))
        labels = mx.broadcast_to(labels, (values.shape[0], batch_size))
        if kind == "box":
            geometric_prompt.append_boxes(values, labels)
        else:
            geometric_prompt.append_points(values, labels)
        return self._apply_prompt(state, edit, run_grounding)

    def add_geometric_prompt(
        self,
        box: Sequence[float],
        label: bool,
        state: ProcessorState,
        *,
        run_grounding: bool = True,
    ) -> ProcessorState:
        """Add a box prompt and, by default, run ``predict``.

        The image needs to be set, but not necessarily the text prompt (the text
        prompt "visual" is used when none was given).
        The box is ``[center_x, center_y, width, height]``, with finite coordinates
        normalized to ``[0, 1]``. The label is a boolean: True for a positive box,
        False for a negative box. For a batch state, the same prompt is appended
        to every image. Invalid prompts are rejected before the state is changed.
        """
        return self._add_geometry("box", box, label, state, run_grounding)

    def add_point_prompt(
        self,
        point: PointInput,
        label: PointLabels,
        state: ProcessorState,
        *,
        run_grounding: bool = True,
    ) -> ProcessorState:
        """Add one or more clicks for the same target and, by default, run ``predict`` once.

        Pass a normalized ``[x, y]`` pair or a sequence of pairs in ``[0, 1]``
        and one boolean for all clicks or one per click. True marks foreground
        and False marks background. The text prompt "visual" is used
        when none was given. For a batch state, the same prompt is appended to
        every image. Invalid prompts are rejected before the state is changed.
        """
        return self._add_geometry("point", point, label, state, run_grounding)

    def predict_raw(self, state: ProcessorState) -> RawPrediction:
        """Fixed-shape device arrays before filtering or original-res upsample.

        Masks and boxes are on the model grid / normalized coordinates and every
        query is present; nothing is thresholded.

        Raises:
            ValueError: If no image or no prompt has been set.
        """
        if "backbone_out" not in state or "geometric_prompt" not in state:
            raise ValueError("Set an image and a text, box or point prompt before predicting.")
        batch_size = _image_count(state)
        find_stage = FindStage(
            img_ids=mx.arange(batch_size, dtype=mx.int64),
            text_ids=mx.zeros((batch_size,), dtype=mx.int64),
        )
        return self.model.predict_raw(
            cast(ProcessorState, state["backbone_out"]),
            find_stage,
            cast(Prompt, state["geometric_prompt"]),
        )

    def predict(self, state: ProcessorState) -> ProcessorState:
        """Filter and write MLX detections into ``state`` at original image size.

        ``boxes`` are pixel XYXY coordinates, ``scores`` strictly exceed the
        confidence threshold, and ``masks`` are Boolean arrays of shape
        ``(N, 1, height, width)``. Batch states hold one array per image for each
        field, preserving each image's dimensions.

        Raises:
            ValueError: Model predictions contain non-finite values.
        """
        detections = self.predict_filtered(state)
        results: dict[str, list[mx.array]] = {
            "boxes": [], "masks": [], "scores": [], "semantic_seg": []
        }
        for item in detections:
            results["boxes"].append(item.boxes)
            results["masks"].append(item.masks.dense())
            results["scores"].append(item.scores)
            results["semantic_seg"].append(
                _upsample_spatial(item.semantic_logits, item.masks.height, item.masks.width)
            )
        for key, values in results.items():
            state[key] = values if "original_heights" in state else values[0]
        return state

    def predict_filtered(self, state: ProcessorState) -> list[ImageDetections]:
        """Filter detections once, leaving the masks on the model grid until requested.

        Returns one result per input image. Iterating each result's ``masks``
        yields Boolean masks. Use ``masks.iter_probabilities()`` for soft masks
        from the same detections without another model pass. The input state
        retains its prompts and is not updated with detections.
        """
        outputs = self.predict_raw(state)
        # Thresholding NaNs can hide failed inference as empty detections or masks.
        finite = mx.all(mx.stack([
            mx.all(mx.isfinite(value))
            for value in cast(Mapping[str, mx.array], outputs).values()
        ]))
        if not scalar_int(finite):
            raise ValueError("SAM 3 returned non-finite predictions")
        batch_sizes = _batch_original_sizes(state)
        sizes = batch_sizes or [
            (cast(int, state["original_height"]), cast(int, state["original_width"]))
        ]
        scores = _presence_weighted_scores(outputs)
        if scores.shape[0] != len(sizes):
            raise ValueError(
                f"Grounding returned {scores.shape[0]} images for a state with "
                f"{len(sizes)} image sizes."
            )
        detections: list[ImageDetections] = []
        for index, (img_h, img_w) in enumerate(sizes):
            keep = _score_keep_indices(scores[index], self.confidence_threshold)
            detections.append(ImageDetections(
                boxes=_boxes_to_original_xyxy(outputs["pred_boxes"][index][keep], img_h, img_w),
                scores=scores[index][keep],
                masks=MaskBatches(
                    outputs["pred_masks"][index][keep], img_h, img_w, self.mask_batch_bytes,
                ),
                semantic_logits=outputs["semantic_seg"][index : index + 1],
            ))
        return detections
