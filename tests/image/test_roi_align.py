"""Chest X-ray ROI Align geometry against TorchVision references."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Protocol, cast

import mlx.core as mx
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from PIL import Image

from sam3_mlx.mlx_runtime import evaluate_boundary, to_numpy
from sam3_mlx.model.roi_align import roi_align
from tests._paths import MEDICAL_FIXTURE_ROOT


def _load_torchvision() -> tuple[ModuleType, ModuleType]:
    return importlib.import_module("torch"), importlib.import_module("torchvision.ops")


def _fixture_image(height: int = 5, width: int = 6) -> NDArray[np.float32]:
    """Read a radiograph crop, with flips distinguishing batches and channels."""
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as image:
        plane = np.asarray(image.convert("L"), dtype=np.float32)[
            128:128 + height, 128:128 + width,
        ] / np.float32(32)
    channels = np.stack((plane, plane[:, ::-1]))
    return np.asarray(np.stack((channels, channels[:, ::-1])), dtype=np.float32)


def test_roi_align_zeroes_samples_beyond_torchvision_boundary() -> None:
    """Retain samples exactly at the supported edge and zero those just beyond it."""
    source = _fixture_image()[:1, :1, :1, :1]
    image = mx.array(source)
    value = float(source[0, 0, 0, 0])
    # A unit box gives one sample at its center; 2**-10 is exact in float32.
    sample_coordinates = (-1.0 - 2**-10, -1.0, 1.0, 1.0 + 2**-10)
    boxes = mx.array(
        [
            [point - 0.5, point - 0.5, point + 0.5, point + 0.5]
            for point in sample_coordinates
        ],
        dtype=mx.float32,
    )

    actual = roi_align(image, [boxes], 1, 1)
    evaluate_boundary(actual)

    np.testing.assert_array_equal(
        to_numpy(actual).reshape(-1),
        np.array([0.0, value, value, 0.0], dtype=np.float32),
    )


def test_bfloat16_roi_geometry_uses_fp32_at_out_of_bounds_boundary() -> None:
    """BF16 inputs retain the FP32 geometry decision at an out-of-bounds edge."""
    torch_mod, torchvision_ops_mod = _load_torchvision()
    torch_tensor = cast(_TorchModule, torch_mod).tensor
    official_roi_align = cast(_TorchVisionOps, torchvision_ops_mod).roi_align

    image = mx.array(_fixture_image(11, 5)[:1, :1]).astype(mx.bfloat16)
    boxes = mx.array([[1.640625, 9.1875, 5.5, 9.25]], dtype=mx.bfloat16)

    actual = roi_align(image, [boxes], 1, 4)
    evaluate_boundary(actual)

    assert actual.dtype == mx.bfloat16
    expected = to_numpy(
        official_roi_align(
            torch_tensor(to_numpy(image.astype(mx.float32))),
            [torch_tensor(to_numpy(boxes.astype(mx.float32)))],
            output_size=(1, 4),
        ).numpy(),
        dtype=np.float32,
    )
    rounded = mx.array(expected).astype(mx.bfloat16).astype(mx.float32)
    np.testing.assert_array_equal(to_numpy(actual.astype(mx.float32)), to_numpy(rounded))
    assert np.all(to_numpy(rounded).reshape(-1)[:3] != 0)
    assert to_numpy(rounded).reshape(-1)[-1] == 0


@pytest.mark.parametrize(
    ("image", "boxes", "height", "error"),
    [
        (mx.array(_fixture_image(2, 2)[0, :1]), [mx.zeros((0, 4))], 1, ValueError),  # input rank
        (mx.array(_fixture_image(2, 2)[:1, :1]), [mx.zeros((1, 5))], 1, ValueError),  # box shape
        (mx.array(_fixture_image(2, 2)[:1, :1]), [], 1, ValueError),  # empty outer sequence
        (
            mx.array(_fixture_image(2, 2)[:1, :1]), [mx.zeros((0, 4))] * 2, 1, ValueError
        ),  # longer than batch
        (mx.array(_fixture_image(2, 2)[:1, :1]).astype(mx.int32), [mx.zeros((0, 4))], 1, TypeError),
        (mx.array(_fixture_image(2, 2)[:1, :1]), [mx.zeros((0, 4), dtype=mx.int32)], 1, TypeError),
        (mx.array(_fixture_image(2, 2)[:1, :1]), [mx.zeros((0, 4))], 0, ValueError),  # output size
        (
            mx.array(_fixture_image(2, 2)[:1, :1]),
            [mx.array([[float("nan"), 0.0, 1.0, 1.0]])],
            1,
            ValueError,
        ),
    ],
    ids=(
        "input-rank",
        "box-shape",
        "empty-outer-sequence",
        "longer-than-batch",
        "integer-input",
        "integer-boxes",
        "output-size",
        "nonfinite-coordinate",
    ),
)
def test_roi_align_rejects_invalid_inputs(
    image: mx.array,
    boxes: list[mx.array],
    height: int,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        roi_align(image, boxes, height, 1)


class _TorchTensor(Protocol):
    def numpy(self) -> object: ...


class _TorchModule(Protocol):
    def tensor(self, data: object) -> _TorchTensor: ...


class _TorchVisionOps(Protocol):
    def roi_align(
        self,
        input: _TorchTensor,
        boxes: list[_TorchTensor],
        output_size: tuple[int, int],
    ) -> _TorchTensor: ...


def test_roi_align_matches_torchvision_when_available() -> None:
    """Compare synthetic ROIs with TorchVision's default adaptive, unaligned mode."""
    torch_mod, torchvision_ops_mod = _load_torchvision()
    torch_tensor = cast(_TorchModule, torch_mod).tensor
    official_roi_align = cast(_TorchVisionOps, torchvision_ops_mod).roi_align

    image = _fixture_image()
    rois = np.array(
        [
            [0, -0.5, 0.25, 5.25, 4.75],
            [1, 1.1, 0.8, 4.4, 3.2],
            [0, 2.1, 1.2, 2.1001, 4.8],
            [1, 1.5, 2.2, 5.2, 2.2001],
            [0, -1.5, -0.5, 3.5, 4.5],
            [1, -20.0, -20.0, 20.0, 20.0],
            [0, 0.01, 0.02, 5.99, 4.98],
            [1, 2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )
    rtol, atol = 1e-5, 1e-6
    scenarios = (
        ("empty", np.zeros((0, 5), dtype=np.float32)),
        ("single-first-batch", rois[:1]),
        ("single-second-batch", rois[1:2]),
        ("many", rois),
    )
    for scenario_name, scenario_rois in scenarios:
        per_image_numpy = [
            scenario_rois[scenario_rois[:, 0] == batch_index, 1:]
            for batch_index in range(image.shape[0])
        ]
        official = official_roi_align(
            torch_tensor(image),
            [torch_tensor(boxes) for boxes in per_image_numpy],
            output_size=(3, 2),
        )
        official_numpy = to_numpy(official.numpy(), dtype=np.float32)
        mlx_boxes = [mx.array(boxes) for boxes in per_image_numpy]
        actual = roi_align(
            mx.array(image),
            tuple(mlx_boxes) if scenario_name == "empty" else mlx_boxes,
            3,
            2,
        )
        evaluate_boundary(actual)
        np.testing.assert_allclose(
            cast(NDArray[np.float32], to_numpy(actual)), official_numpy, rtol=rtol, atol=atol
        )


@given(
    raw_boxes=st.lists(
        st.tuples(
            st.floats(-8.0, 12.0, allow_nan=False, allow_infinity=False, width=32),
            st.floats(-8.0, 12.0, allow_nan=False, allow_infinity=False, width=32),
            st.floats(-8.0, 12.0, allow_nan=False, allow_infinity=False, width=32),
            st.floats(-8.0, 12.0, allow_nan=False, allow_infinity=False, width=32),
        ),
        min_size=0,
        max_size=6,
    ),
    pooled_h=st.integers(1, 5),
    pooled_w=st.integers(1, 5),
)
@settings(max_examples=40, deadline=None)
def test_roi_align_handles_inverted_and_arbitrary_boxes_like_torchvision(
    raw_boxes: list[tuple[float, float, float, float]],
    pooled_h: int,
    pooled_w: int,
) -> None:
    """Arbitrary, degenerate, and inverted boxes stay finite and match TorchVision."""
    torch_mod, torchvision_ops_mod = _load_torchvision()
    torch_tensor = cast(_TorchModule, torch_mod).tensor
    official_roi_align = cast(_TorchVisionOps, torchvision_ops_mod).roi_align

    image = _fixture_image(5, 6)[:1]
    boxes_np = np.asarray(raw_boxes, dtype=np.float32).reshape(-1, 4)
    official = official_roi_align(
        torch_tensor(image),
        [torch_tensor(boxes_np)],
        output_size=(pooled_h, pooled_w),
    )
    official_np = to_numpy(official.numpy(), dtype=np.float32)

    actual = roi_align(mx.array(image), [mx.array(boxes_np)], pooled_h, pooled_w)
    evaluate_boundary(actual)
    actual_np = to_numpy(actual, dtype=np.float32)

    assert actual_np.shape == (len(boxes_np), image.shape[1], pooled_h, pooled_w)
    assert np.isfinite(actual_np).all()
    np.testing.assert_allclose(actual_np, official_np, rtol=1e-5, atol=1e-6)


def test_roi_align_handles_huge_boxes_fast_and_rejects_overflow_span() -> None:
    """Huge finite boxes stay bounded to feature bounds and overflowing spans fail fast."""
    import time

    image = mx.array(_fixture_image(5, 6)[:1])
    boxes = mx.array([[0.0, 0.0, 1e8, 1e8]], dtype=mx.float32)
    started = time.perf_counter()
    actual = roi_align(image, [boxes], 2, 2)
    evaluate_boundary(actual)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert np.isfinite(to_numpy(actual)).all()

    with pytest.raises(ValueError, match="finite"):
        roi_align(image, [mx.array([[-3e38, 0.0, 3e38, 1.0]], dtype=mx.float32)], 1, 1)
