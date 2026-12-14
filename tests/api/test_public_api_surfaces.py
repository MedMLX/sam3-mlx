from __future__ import annotations

from tests._images import chest_frame

import numpy as np
import pytest
from PIL import Image

import sam3_mlx
import sam3_mlx.model.sam3_video_inference as sam3_video_inference
from tests.api._stubs import FRAME_SIZE, FakeImageProcessor, StubImageModel


def _frames(count: int) -> list[Image.Image]:
    return [chest_frame(FRAME_SIZE, marker=index) for index in range(count)]


def test_video_predictor_session_api_uses_official_output_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise selected-frame session wiring and outputs with a fake processor."""
    monkeypatch.setattr(sam3_video_inference, "Sam3Processor", FakeImageProcessor)
    predictor = sam3_mlx.build_sam3_predictor(
        image_model=StubImageModel(),
        resolution=14,
    )

    session_id = predictor.start_session(_frames(2))["session_id"]
    add = predictor.add_prompt(session_id, frame_idx=0, text="object")
    stream = list(predictor.propagate_in_video(session_id))

    add_outputs = add["outputs"]
    assert set(add_outputs) == {
        "out_binary_masks",
        "out_boxes_xywh",
        "out_obj_ids",
        "out_probs",
    }
    np.testing.assert_array_equal(add_outputs["out_obj_ids"], np.array([0]))
    np.testing.assert_allclose(
        add_outputs["out_probs"], np.array([0.91], dtype=np.float32)
    )
    assert add_outputs["out_binary_masks"].shape == (1, 480, 640)
    assert [(item["frame_index"], set(item["outputs"])) for item in stream] == [
        (0, set(add_outputs)),
        (1, set(add_outputs)),
    ]
    assert predictor.close_session(session_id)["is_success"] is True


def test_selected_frame_uses_bounded_lru_for_backbone_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A two-frame cache reuses frame 1 and evicts the least recently used frames."""
    set_image_calls: list[object] = []

    class _CountingImageProcessor(FakeImageProcessor):
        def set_image(self, image: object) -> dict[str, object]:
            set_image_calls.append(image)
            return super().set_image(image)

    monkeypatch.setattr(sam3_video_inference, "Sam3Processor", _CountingImageProcessor)
    predictor = sam3_mlx.build_sam3_predictor(
        image_model=StubImageModel(),
        resolution=14,
        frame_feature_cache_size=2,
    )
    session_id = predictor.start_session(_frames(3))["session_id"]
    predictor.add_prompt(session_id, frame_idx=0, text="object")

    list(predictor.propagate_in_video(session_id, propagation_direction="forward"))
    assert len(set_image_calls) == 3

    predictor.add_prompt(session_id, frame_idx=1, text="object")
    assert len(set_image_calls) == 3

    predictor.add_prompt(session_id, frame_idx=0, text="object")
    assert len(set_image_calls) == 4
    predictor.add_prompt(session_id, frame_idx=2, text="object")
    assert len(set_image_calls) == 5


@pytest.mark.parametrize("reverse", [False, True])
def test_revisiting_a_range_keeps_the_nearest_upcoming_encodings(
    monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    """A jump across two misses must not evict the entire overlapping range."""
    encoded: list[int] = []

    class CountingProcessor(FakeImageProcessor):
        def set_image(self, image: object) -> dict[str, object]:
            assert isinstance(image, Image.Image)
            pixel = image.getpixel((0, 0))
            assert isinstance(pixel, tuple)
            encoded.append(int(pixel[0]))
            return super().set_image(image)

    monkeypatch.setattr(sam3_video_inference, "Sam3Processor", CountingProcessor)
    predictor = sam3_mlx.build_sam3_predictor(
        image_model=StubImageModel(), frame_feature_cache_size=4,
    )
    session = predictor.start_session(_frames(7))["session_id"]
    seed = 3 if reverse else 2
    direction = "backward" if reverse else "forward"
    predictor.add_prompt(session, frame_idx=seed, text="object")
    list(predictor.propagate_in_video(session, direction, seed, 3))
    output = list(predictor.propagate_in_video(
        session, direction, 6 if reverse else 0, 6 if reverse else 5,
    ))
    assert [item["frame_index"] for item in output] == (
        list(range(5, -1, -1)) if reverse else list(range(6))
    )
    assert encoded == ([3, 2, 1, 0, 5, 4, 0] if reverse else [2, 3, 4, 5, 0, 1, 5])


@pytest.mark.parametrize(("slots", "expected"), [(0, 4), (1, 3), (2, 2)])
def test_video_cache_honors_array_bytes_and_shared_pyramid_levels(
    monkeypatch: pytest.MonkeyPatch, slots: int, expected: int,
) -> None:
    """An oversized frame still predicts, and aliased feature arrays count only once."""
    calls: list[object] = []

    class PyramidProcessor(FakeImageProcessor):
        def set_image(self, image: object) -> dict[str, object]:
            calls.append(image)
            state = super().set_image(image)
            level = np.ones(128, dtype=np.float32)
            state["backbone_out"] = {"backbone_fpn": [level], "vision_features": level}
            return state

    frame_bytes = FRAME_SIZE[0] * FRAME_SIZE[1] + (4 + 1 + 128) * 4
    monkeypatch.setattr(sam3_video_inference, "Sam3Processor", PyramidProcessor)
    predictor = sam3_mlx.build_sam3_predictor(
        image_model=StubImageModel(),
        frame_feature_cache_bytes=max(1, slots * frame_bytes),
    )
    session = predictor.start_session(_frames(2))["session_id"]
    for index in (0, 0, 1, 0):
        out = predictor.add_prompt(session, frame_idx=index, text="object")
        np.testing.assert_array_equal(out["outputs"]["out_obj_ids"], [0])
    assert len(calls) == expected
