"""The subset of the image model used for interactive-only file requests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlx.core as mx
from mlx import nn
import numpy as np

from sam3_mlx.mlx_runtime import evaluate_boundary, to_numpy
from sam3_mlx.model.sam1_task_predictor import FEATURE_SIZES, postprocess_masks
from sam3_mlx.model.sam3_image_processor import transform
from sam3_mlx.precision import cast_visual_input, model_precision
from sam3_mlx.resolutions import DEFAULT_IMAGE_RESOLUTION

if TYPE_CHECKING:
    from PIL import Image

    from sam3_mlx.model.sam3_image import Sam3Image


class InteractiveImage(nn.Module):
    """Retain the trunk, interactive pyramid and prompt predictor after checkpoint validation."""

    def __init__(self, model: Sam3Image) -> None:
        super().__init__()
        neck = model.backbone.vision_backbone
        if neck.sam2_convs is None or model.inst_interactive_predictor is None:
            raise ValueError("Interactive segmentation requires both the pyramid and predictor.")
        self.trunk = neck.trunk
        self.heads = neck.sam2_convs[:len(FEATURE_SIZES)]
        self.predictor = model.inst_interactive_predictor

    def encode(self, image: Image.Image) -> list[mx.array]:
        """Project each level before building the next, retaining only decoder inputs."""
        batch = transform(image, DEFAULT_IMAGE_RESOLUTION)[None]
        trunk = self.trunk(cast_visual_input(batch, model_precision(self)), staged=True)
        decoder = self.predictor.model.sam_mask_decoder
        features: list[mx.array] = []
        for index, head in enumerate(self.heads):
            level = mx.transpose(head(trunk), (0, 3, 1, 2))
            if index == 0:
                level = decoder.conv_s0(level)
            elif index == 1:
                level = decoder.conv_s1(level)
            evaluate_boundary(level)
            features.append(level)
        return features

    def best_mask(
        self,
        features: list[mx.array],
        original_size: tuple[int, int],
        *,
        box: np.ndarray | None,
        points: np.ndarray | None,
        labels: np.ndarray | None,
        threshold: float,
        previous: mx.array | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray, mx.array | None]:
        """Select by predicted IoU, returning the full mask, score and model-grid logits."""
        logits, scores = self.predictor.predict_low_res(
            features, original_size, box=box, point_coords=points, point_labels=labels,
            mask_input=None if previous is None else mx.clip(previous, -32, 32).astype(mx.float32),
            multimask_output=box is None and points is not None and len(points) == 1,
        )
        values = to_numpy(scores[0].astype(mx.float32))
        best = int(values.argmax())
        if values[best] <= threshold:
            return None, values[:0], None
        selected = logits[:, best : best + 1]
        mask = postprocess_masks(selected, original_size, binary=True)
        return to_numpy(mask[0, 0]), values[best : best + 1], selected
