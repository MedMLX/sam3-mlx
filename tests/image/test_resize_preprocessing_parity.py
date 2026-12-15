"""Resize rounding agrees with the original Apple Silicon FP32 TorchVision path."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt
from hypothesis import example, given, settings
from hypothesis import strategies as st
from PIL import Image

import sam3_mlx.model.sam3_image_processor as image_processor
from sam3_mlx.mlx_runtime import to_numpy
from sam3_mlx.model.sam3_image_processor import transform
from tests._paths import MEDICAL_FIXTURE_ROOT
from tests._resize_reference import official_resize

_resize_weights_1d = cast(
    Callable[[int, int], tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]],
    vars(image_processor)["_resize_weights_1d"],
)


def transform_bytes(pixels: npt.NDArray[np.uint8], resolution: int) -> npt.NDArray[np.uint8]:
    """Recover the rounded RGB levels from the public normalized transform."""
    normalized = to_numpy(
        transform(Image.fromarray(pixels), resolution=resolution), dtype=np.float32
    )
    return np.rint((normalized.transpose(1, 2, 0) + 1.0) * 127.5).astype(np.uint8)


def test_real_image_resize_matches_torchvision_exactly() -> None:
    """Compare resize on the repository's sourced chest X-ray."""
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    np.testing.assert_array_equal(
        transform_bytes(pixels, 1008),
        official_resize(pixels, (1008, 1008)),
    )


@given(
    height=st.integers(2, 96),
    width=st.integers(2, 96),
    resolution=st.sampled_from([14, 28, 42, 56, 70, 84, 98]),
    x=st.integers(0, 100),
    y=st.integers(0, 100),
)
@settings(max_examples=30, deadline=None)
@example(height=66, width=2, resolution=42, x=0, y=1)
def test_resize_preserves_uint8_contract_across_random_aspect_ratios(
    height: int, width: int, resolution: int, x: int, y: int
) -> None:
    """Compare real-image crops of varied aspect ratios against TorchVision."""
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)[y:y + height, x:x + width]
    size = (resolution, resolution)
    resized = transform_bytes(pixels, resolution)
    assert resized.shape == (*size, 3)
    assert resized.dtype == np.uint8
    np.testing.assert_array_equal(resized, official_resize(pixels, size))


@given(
    in_size=st.integers(1, 512),
    out_size=st.integers(1, 512),
)
@settings(max_examples=60, deadline=None)
def test_resize_weights_total_is_positive_and_normalized(
    in_size: int, out_size: int
) -> None:
    """Every output row of ``_resize_weights_1d`` has valid indices and positive normalized sum."""
    indices, weights = _resize_weights_1d(in_size, out_size)
    assert indices.shape == weights.shape
    assert indices.shape[0] == out_size
    assert indices.shape[1] >= 1
    assert np.all(indices >= 0) and np.all(indices < in_size)
    assert np.isfinite(weights).all()
    assert np.all(weights >= 0.0)
    row_sums = weights.sum(axis=1)
    assert np.all(row_sums > 0.0)
    np.testing.assert_allclose(row_sums, np.ones(out_size, dtype=np.float32), rtol=0.0, atol=1e-5)
