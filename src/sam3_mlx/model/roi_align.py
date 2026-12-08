"""MLX port of TorchVision's ``roi_align`` with adaptive sampling (NCHW features, bilinear sampling)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import cast

import mlx.core as mx
from medmlx_core.typing import MetalKernel

from sam3_mlx.mlx_runtime import evaluate_boundary

_SOURCE = r"""
    uint idx_hw = thread_position_in_grid.x;
    uint c = thread_position_in_grid.y;
    uint k = thread_position_in_grid.z;
    int PH = out_hw[0];
    int PW = out_hw[1];
    int C = input_shape[1];
    int H = input_shape[2];
    int W = input_shape[3];
    if ((int)idx_hw >= PH * PW || (int)c >= C || (int)k >= rois_shape[0]) return;
    int pw = (int)idx_hw % PW;
    int ph = (int)idx_hw / PW;

    int batch_idx = batch_ind[k];
    size_t roi_off = size_t(k) * 4;
    float roi_start_w = rois[roi_off];
    float roi_start_h = rois[roi_off + 1];
    float roi_end_w = rois[roi_off + 2];
    float roi_end_h = rois[roi_off + 3];

    // Reject non-finite box spans that overflow float32 subtraction.
    float span_w = roi_end_w - roi_start_w;
    float span_h = roi_end_h - roi_start_h;
    if (!isfinite(span_w) || !isfinite(span_h)) {
        out[(size_t(k) * C + c) * size_t(PH) * PW + idx_hw] = T(0.0f / 0.0f);
        return;
    }

    // Clamp inverted or degenerate box extents to at least 1 pixel, matching TorchVision.
    float roi_width = max(span_w, 1.0f);
    float roi_height = max(span_h, 1.0f);
    float bin_size_h = roi_height / float(PH);
    float bin_size_w = roi_width / float(PW);

    float grid_h_f = max(ceil(roi_height / float(PH)), 1.0f);
    float grid_w_f = max(ceil(roi_width / float(PW)), 1.0f);
    float count = grid_h_f * grid_w_f;

    float y0 = roi_start_h + float(ph) * bin_size_h;
    float x0 = roi_start_w + float(pw) * bin_size_w;
    float step_y = bin_size_h / grid_h_f;
    float step_x = bin_size_w / grid_w_f;
    float lo_y_f = (-1.0f - y0) * (grid_h_f / bin_size_h) - 0.5f;
    float hi_y_f = (float(H) - y0) * (grid_h_f / bin_size_h) - 0.5f;
    float lo_x_f = (-1.0f - x0) * (grid_w_f / bin_size_w) - 0.5f;
    float hi_x_f = (float(W) - x0) * (grid_w_f / bin_size_w) - 0.5f;
    float iy_start_f = clamp(floor(lo_y_f) - 1.0f, 0.0f, grid_h_f);
    float iy_end_f = clamp(ceil(hi_y_f) + 2.0f, 0.0f, grid_h_f);
    float ix_start_f = clamp(floor(lo_x_f) - 1.0f, 0.0f, grid_w_f);
    float ix_end_f = clamp(ceil(hi_x_f) + 2.0f, 0.0f, grid_w_f);
    int n_y = (iy_end_f > iy_start_f && iy_start_f < 16777216.0f)
        ? min(H + 8, int(iy_end_f - iy_start_f))
        : 0;
    int n_x = (ix_end_f > ix_start_f && ix_start_f < 16777216.0f)
        ? min(W + 8, int(ix_end_f - ix_start_f))
        : 0;

    size_t base_in = (size_t(batch_idx) * C + c) * size_t(H) * W;

    float output_val = 0.0f;
    for (int ky = 0; ky < n_y; ++ky) {
        float y = y0 + (iy_start_f + float(ky) + 0.5f) * step_y;
        // Guard bounds before clamping/int32 conversion so large coordinates cannot overflow.
        if (y < -1.0f || y > float(H)) continue;
        float yc = y <= 0.0f ? 0.0f : y;
        int y_low = int(yc);
        int y_high;
        if (y_low >= H - 1) {
            y_high = y_low = H - 1;
            yc = float(y_low);
        } else {
            y_high = y_low + 1;
        }
        float ly = yc - float(y_low);
        float hy = 1.0f - ly;
        size_t row_low_off = base_in + size_t(y_low) * W;
        size_t row_high_off = base_in + size_t(y_high) * W;

        for (int kx = 0; kx < n_x; ++kx) {
            float x = x0 + (ix_start_f + float(kx) + 0.5f) * step_x;
            if (x < -1.0f || x > float(W)) continue;
            float xc = x <= 0.0f ? 0.0f : x;
            int x_low = int(xc);
            int x_high;
            if (x_low >= W - 1) {
                x_high = x_low = W - 1;
                xc = float(x_low);
            } else {
                x_high = x_low + 1;
            }
            float lx = xc - float(x_low);
            float hx = 1.0f - lx;

            float v1 = float(input[row_low_off + x_low]);
            float v2 = float(input[row_low_off + x_high]);
            float v3 = float(input[row_high_off + x_low]);
            float v4 = float(input[row_high_off + x_high]);

            float w1 = hy * hx;
            float w2 = hy * lx;
            float w3 = ly * hx;
            float w4 = ly * lx;

            output_val += w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4;
        }
    }
    out[(size_t(k) * C + c) * size_t(PH) * PW + idx_hw] = T(output_val / count);
"""


@lru_cache(maxsize=1)
def _kernel() -> MetalKernel:
    """Construct or retrieve the cached fused ROI Align Metal kernel."""
    return cast(
        MetalKernel,
        mx.fast.metal_kernel(
            name="sam3_roi_align",
            input_names=["input", "rois", "batch_ind", "out_hw"],
            output_names=["out"],
            source=_SOURCE,
        ),
    )


def roi_align(
    input: mx.array,
    boxes: Sequence[mx.array],
    height: int,
    width: int,
) -> mx.array:
    """Pool each region of interest to a fixed ``height`` x ``width`` grid.

    Mirrors ``torchvision.ops.roi_align`` with ``spatial_scale=1``,
    ``sampling_ratio=-1`` (adaptive sample count from each ROI's size) and
    ``aligned=False`` (average of bilinear samples per bin; ROI sides are
    clamped to at least 1, including inverted boxes where ``x2 < x1`` or
    ``y2 < y1``), except that the output size is passed as separate
    ``height`` and ``width``.

    Args:
        input: Features of shape ``(N, C, H, W)`` (channels-first), floating
            dtype with positive ``H`` and ``W``.
        boxes: Nonempty sequence of at most ``N`` floating ``(L_i, 4)`` xyxy
            arrays in feature-map pixels; entry ``i`` holds the boxes of batch
            element ``i``.
        height: Output bin rows.
        width: Output bin columns.

    Returns:
        ``(sum L_i, C, height, width)`` array with the dtype of ``input``.

    This call evaluates the graph once when ``boxes`` is nonempty to check that
    box coordinates are finite.

    Raises:
        TypeError: If ``input`` or a box array is not floating.
        ValueError: On a wrong rank or box shape, non-positive input spatial
            dimensions or output size, an empty or longer-than-batch ``boxes``,
            or a non-finite box coordinate.
    """
    if input.ndim != 4:
        raise ValueError(f"`input` must be a 4D (N, C, H, W) array; got shape {input.shape}.")
    batch_size, channels, in_height, in_width = input.shape
    if in_height < 1 or in_width < 1:
        raise ValueError(
            f"`input` spatial dimensions must be positive; got {(in_height, in_width)}."
        )
    input_dtype = input.dtype
    if not mx.issubdtype(input_dtype, mx.floating) or not all(
        mx.issubdtype(image_boxes.dtype, mx.floating) for image_boxes in boxes
    ):
        raise TypeError("`input` and `boxes` must have floating-point dtypes.")
    if height < 1 or width < 1:
        raise ValueError(f"Output size must be positive; got {(height, width)}.")
    if not boxes or len(boxes) > batch_size:
        raise ValueError(f"`boxes` must hold 1 to {batch_size} per-image arrays.")
    if any(image_boxes.ndim != 2 or image_boxes.shape[1] != 4 for image_boxes in boxes):
        raise ValueError("Each `boxes` entry must have shape (L, 4).")

    rois = mx.concat(list(boxes), axis=0)  # [K, 4]
    roi_count = rois.shape[0]
    if roi_count == 0:
        return mx.zeros((0, channels, height, width), dtype=input_dtype)
    if rois.dtype != mx.float32:
        rois = rois.astype(mx.float32)

    spans = rois[:, 2:] - rois[:, :2]
    finite = mx.all(mx.isfinite(rois)) & mx.all(mx.isfinite(spans))
    evaluate_boundary(finite)
    if not finite.item():
        raise ValueError("ROI box coordinates and spans must be finite.")

    roi_batch_ind = mx.array(
        [index for index, image_boxes in enumerate(boxes) for _ in range(image_boxes.shape[0])],
        dtype=mx.int32,
    )
    out_hw = mx.array([height, width], dtype=mx.int32)
    spatial = height * width
    outputs = _kernel()(
        inputs=[input, rois, roi_batch_ind, out_hw],
        template=[("T", input_dtype)],
        output_shapes=[(roi_count, channels, height, width)],
        output_dtypes=[input_dtype],
        grid=(spatial, channels, roi_count),
        threadgroup=(min(spatial, 64), min(channels, 4), 1),
    )
    return outputs[0]
