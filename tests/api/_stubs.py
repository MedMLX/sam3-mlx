"""Fake image processor and model stand-ins with the ``Sam3Processor`` surface.

``set_image`` returns one synthetic object (mask, box and score) for a 640 x 480
frame; the prompt methods record the prompt in a copy of the state.
"""

from collections.abc import Mapping

import mlx.core as mx
import numpy as np

from sam3_mlx.model.data_misc import FindStage
from sam3_mlx.model.geometry_encoders import Prompt
from sam3_mlx.model.prompt_state import PointInput, PointLabels
from sam3_mlx.model.sam3_image import RawPrediction

FRAME_SIZE = (640, 480)


class _StubBackbone:
    def forward_image(self, samples: mx.array, /) -> Mapping[str, object]:
        del samples
        raise AssertionError("stub backbone should not be called")

    def forward_text(self, captions: list[str], /) -> Mapping[str, mx.array]:
        del captions
        raise AssertionError("stub backbone should not be called")


class StubImageModel:
    """Inert ``ProcessorModel`` stand-in for tests that patch ``Sam3Processor``."""

    def __init__(self) -> None:
        self.backbone = _StubBackbone()
        self.inst_interactive_predictor: object | None = None

    def predict_raw(
        self,
        backbone_out: Mapping[str, object],
        find_input: FindStage,
        geometric_prompt: Prompt,
    ) -> RawPrediction:
        del backbone_out, find_input, geometric_prompt
        raise AssertionError("stub model should not be called")


class FakeImageProcessor:
    def __init__(
        self,
        image_model: object,
        resolution: int = 1008,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.image_model = image_model
        self.resolution = resolution
        self.confidence_threshold = confidence_threshold

    def set_image(self, image: object) -> dict[str, object]:
        del image
        mask = np.zeros((1, FRAME_SIZE[1], FRAME_SIZE[0]), dtype=bool)
        mask[:, 10:20, 30:45] = True
        return {
            "masks": mask,
            "boxes": np.array([[30.0, 10.0, 45.0, 20.0]], dtype=np.float32),
            "scores": np.array([0.91], dtype=np.float32),
        }

    def set_text_prompt(
        self,
        prompt: str,
        state: dict[str, object],
        *,
        run_grounding: bool = True,
    ) -> dict[str, object]:
        del run_grounding
        return {**state, "text_prompt": prompt}

    def add_geometric_prompt(
        self,
        box: list[float],
        label: bool,
        state: dict[str, object],
        *,
        run_grounding: bool = True,
    ) -> dict[str, object]:
        del run_grounding
        return {**state, "box_prompt": (box, label)}

    def add_point_prompt(
        self,
        point: PointInput,
        label: PointLabels,
        state: dict[str, object],
        *,
        run_grounding: bool = True,
    ) -> dict[str, object]:
        del run_grounding
        return {**state, "point_prompt": (point, label)}

    def predict(self, state: dict[str, object]) -> dict[str, object]:
        return state
