"""``close_session`` memory cleanup: garbage collection and the MLX buffer cache."""

from __future__ import annotations

import mlx.core as mx
import pytest

import sam3_mlx.model.sam3_video_inference as sam3_video_inference
import sam3_mlx.model.sam3_video_predictor as predictor_module
from sam3_mlx.model.sam3_video_inference import Sam3VideoInference
from sam3_mlx.model.sam3_video_predictor import Sam3VideoPredictor
from tests._images import chest_frame
from tests.api._stubs import FRAME_SIZE, FakeImageProcessor, StubImageModel


@pytest.fixture(autouse=True)
def _patch_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sam3_video_inference, "Sam3Processor", FakeImageProcessor)


def _predictor() -> Sam3VideoPredictor:
    """Create two radiograph sessions so closing one leaves a live peer."""
    predictor = Sam3VideoPredictor(Sam3VideoInference(image_model=StubImageModel()))
    for session_id in ("closed", "retained"):
        predictor.start_session([chest_frame(FRAME_SIZE)], session_id=session_id)
    return predictor


def _record_cleanup(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(predictor_module.gc, "collect", lambda: events.append("collect"))
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("clear"))
    return events


@pytest.mark.parametrize(
    ("run_gc_collect", "expected"), [(True, ["collect", "clear"]), (False, [])]
)
def test_close_runs_cleanup_only_when_requested(
    monkeypatch: pytest.MonkeyPatch, run_gc_collect: bool, expected: list[str]
) -> None:
    """``run_gc_collect`` collects garbage and clears the MLX cache after closing."""
    predictor = _predictor()
    events = _record_cleanup(monkeypatch)
    assert predictor.close_session("closed", run_gc_collect=run_gc_collect) == {
        "is_success": True
    }
    assert events == expected
    predictor.add_prompt("retained", frame_idx=0, text="object")


def test_missing_session_close_does_no_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing an unknown session succeeds without touching memory."""
    predictor = _predictor()
    events = _record_cleanup(monkeypatch)
    assert predictor.close_session("absent") == {"is_success": True}
    assert events == []
