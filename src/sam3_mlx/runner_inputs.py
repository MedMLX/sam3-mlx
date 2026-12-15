"""Shared SAM 3 request validation for MedMLX preflight and execution."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.files import PathLike

from sam3_mlx.model.prompt_state import PointInput, PointLabels, validate_threshold
from sam3_mlx.precision import PrecisionPolicy, parse_precision
from sam3_mlx.resolutions import DEFAULT_IMAGE_RESOLUTION, PATCH_SIZE

type UnitBox = tuple[float, float, float, float]
type UnitPoint = tuple[float, float]
type PromptMode = Literal["grounding", "interactive"]


@dataclass(frozen=True)
class ModelOptions:
    """Settings shared by every case in a loaded session."""

    mode: PromptMode
    precision: PrecisionPolicy
    weights_path: Path | None
    interactive_weights_path: Path | None


@dataclass(frozen=True)
class ImageRequest:
    """One image or frame with normalized prompts and an output destination."""

    options: ModelOptions
    path: Path
    output_dir: Path
    overwrite: bool
    save_union_mask: bool
    frame_index: int | None
    prompt: str | None
    box: UnitBox | None
    box_label: bool
    points: tuple[UnitPoint, ...]
    point_labels: tuple[bool, ...]
    threshold: float
    resolution: int


def _require_bool(name: str, value: object) -> bool:
    """Require a boolean request value."""
    if not isinstance(value, bool):
        raise InvalidInputError(f"{name} must be true or false, got {value!r}")
    return value


def _require_optional_text(name: str, value: object) -> str | None:
    """Require a nonblank text prompt when provided."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise InvalidInputError(f"{name} must be a non-empty string")
    return value


def _require_path(name: str, value: object) -> Path:
    """Reject empty paths before they can resolve to the working directory."""
    if isinstance(value, str | os.PathLike):
        path = os.fspath(cast(PathLike | os.PathLike[bytes], value))
        if isinstance(path, str) and path.strip():
            return Path(path)
    raise InvalidInputError(f"{name} must be a nonempty path")


def _require_positive_multiple(name: str, value: object, multiple: int) -> int:
    """Require a positive integer multiple for the named control."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
        or value % multiple != 0
    ):
        raise InvalidInputError(f"{name} must be a positive multiple of {multiple}")
    return value


def _require_non_negative_int(name: str, value: object) -> int:
    """Require a nonnegative integer and reject boolean values."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidInputError(f"{name} must be a non-negative integer")
    return value


def _numbers(values: Sequence[object], name: str) -> list[float]:
    """Convert a sequence of numeric, nonboolean inputs to floats."""
    numbers: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise InvalidInputError(f"{name} values must be numbers")
        if not 0 <= value <= 1:
            raise InvalidInputError(f"{name} values must be finite and normalized to [0, 1]")
        numbers.append(float(value))
    return numbers


def _validate_unit_box(box: object, name: str) -> UnitBox:
    """Validate a finite ``[cx, cy, w, h]`` box with every value in [0, 1] and positive size."""
    if isinstance(box, str | bytes | bytearray) or not isinstance(box, Sequence):
        raise InvalidInputError(f"{name} must be a [cx, cy, w, h] sequence")
    raw_values = list(cast("Sequence[object]", box))
    if len(raw_values) != 4:
        raise InvalidInputError(f"{name} must have exactly 4 values [cx, cy, w, h]")
    cx, cy, w, h = _numbers(raw_values, name)
    if np.float32(w) <= 0.0 or np.float32(h) <= 0.0:
        raise InvalidInputError(f"{name} width and height must be positive")
    return cx, cy, w, h


def _validate_unit_point(point: object, name: str) -> UnitPoint:
    """Validate finite normalized image coordinates in the unit square."""
    if isinstance(point, str | bytes | bytearray) or not isinstance(point, Sequence):
        raise InvalidInputError(f"{name} must be an [x, y] sequence")
    raw_values = list(cast("Sequence[object]", point))
    if len(raw_values) != 2:
        raise InvalidInputError(f"{name} must have exactly 2 values [x, y]")
    x, y = _numbers(raw_values, name)
    return x, y


def _clicks(
    coordinates: object, labels: object,
) -> tuple[tuple[UnitPoint, ...], tuple[bool, ...]]:
    """Normalize one click or a set of clicks describing the same target."""
    name = "point_xy_normalized"
    if coordinates is None:
        _require_bool("point_label", labels)
        return (), ()
    if not isinstance(coordinates, Sequence) or isinstance(coordinates, str | bytes | bytearray):
        raise InvalidInputError(f"{name} must be an [x, y] pair or a sequence of pairs")
    values = cast(Sequence[object], coordinates)
    if not values:
        raise InvalidInputError(f"{name} must contain at least one point")
    points = (
        tuple(_validate_unit_point(item, name) for item in values)
        if isinstance(values[0], Sequence)
        else (_validate_unit_point(values, name),)
    )
    if isinstance(labels, bool):
        return points, (labels,) * len(points)
    if not isinstance(labels, Sequence) or isinstance(labels, str | bytes | bytearray):
        raise InvalidInputError("point_label must be a boolean or one boolean per point")
    flags = tuple(_require_bool("point_label", value) for value in cast(Sequence[object], labels))
    if len(flags) != len(points):
        raise InvalidInputError("point_label must have one label per point")
    return points, flags


def refinement_request(
    previous: ImageRequest, *, output_dir: PathLike, overwrite: bool,
    point_xy_normalized: PointInput, point_label: PointLabels,
) -> ImageRequest:
    """Append correction clicks without changing the image, box, threshold or prior clicks."""
    points, labels = _clicks(point_xy_normalized, point_label)
    if not points:
        raise InvalidInputError("Refinement requires at least one additional point")
    return replace(
        previous, output_dir=_require_path("output_dir", output_dir),
        overwrite=_require_bool("overwrite", overwrite), points=previous.points + points,
        point_labels=previous.point_labels + labels,
    )


def model_options(
    *, weights_path: PathLike | None, precision: PrecisionPolicy, mode: PromptMode,
    interactive_weights_path: PathLike | None,
) -> ModelOptions:
    """Validate loading options without importing MLX or downloading weights."""
    if mode not in ("grounding", "interactive"):
        raise InvalidInputError("mode must be 'grounding' or 'interactive'")
    if interactive_weights_path is not None and mode != "interactive":
        raise InvalidInputError("interactive_weights_path requires mode='interactive'")
    try:
        policy = parse_precision(precision)
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    return ModelOptions(
        mode, policy,
        None if weights_path is None else _require_path("weights_path", weights_path),
        None if interactive_weights_path is None
        else _require_path("interactive_weights_path", interactive_weights_path),
    )


def validate_arguments(
    *,
    image_path: PathLike | None = None,
    video_path: PathLike | None = None,
    output_dir: PathLike,
    overwrite: bool = False,
    prompt: str | None = None,
    box_cxcywh_normalized: Sequence[float] | None = None,
    box_label: bool = True,
    point_xy_normalized: PointInput | None = None,
    point_label: PointLabels = True,
    confidence_threshold: float = 0.5,
    resolution: int = DEFAULT_IMAGE_RESOLUTION,
    frame_index: int = 0,
    weights_path: PathLike | None = None,
    precision: PrecisionPolicy = "fp32",
    mode: PromptMode = "grounding",
    interactive_weights_path: PathLike | None = None,
    save_union_mask: bool = False,
) -> ImageRequest:
    """Check controls and prompt combinations before resolving any input files."""
    if image_path is not None and video_path is None:
        input_path, video = image_path, False
    elif video_path is not None and image_path is None:
        input_path, video = video_path, True
    else:
        raise InvalidInputError("Pass exactly one of image_path or video_path")
    if prompt is None and box_cxcywh_normalized is None and point_xy_normalized is None:
        raise InvalidInputError(
            "Pass at least one of prompt, box_cxcywh_normalized, or point_xy_normalized"
        )
    prompt = _require_optional_text("prompt", prompt)
    box = (
        None if box_cxcywh_normalized is None
        else _validate_unit_box(box_cxcywh_normalized, "box_cxcywh_normalized")
    )
    points, point_labels = _clicks(point_xy_normalized, point_label)
    box_label = _require_bool("box_label", box_label)
    overwrite = _require_bool("overwrite", overwrite)
    save_union_mask = _require_bool("save_union_mask", save_union_mask)
    confidence_threshold = validate_threshold(confidence_threshold)
    resolution = _require_positive_multiple("resolution", resolution, PATCH_SIZE)
    frame_index = _require_non_negative_int("frame_index", frame_index)
    if not video and frame_index != 0:
        raise InvalidInputError("frame_index only applies to video_path inputs")
    kind = "video_path" if video else "image_path"
    options = model_options(
        mode=mode, precision=precision, weights_path=weights_path,
        interactive_weights_path=interactive_weights_path,
    )
    if options.mode == "interactive":
        if prompt is not None:
            raise InvalidInputError("Text prompts require mode='grounding'")
        if resolution != DEFAULT_IMAGE_RESOLUTION:
            raise InvalidInputError(
                f"Interactive prompts require resolution={DEFAULT_IMAGE_RESOLUTION}"
            )
        if box is not None and not box_label:
            raise InvalidInputError("Interactive boxes must be positive")
        if box is not None:
            # The interactive predictor consumes corners, even when a nonzero
            # center-format width or height rounds away during conversion.
            cx, cy, w, h = box
            if np.float32(cx - w / 2) >= np.float32(cx + w / 2) or (
                np.float32(cy - h / 2) >= np.float32(cy + h / 2)
            ):
                raise InvalidInputError("Interactive box corners must be distinct in float32")
        if box is None and not any(point_labels):
            raise InvalidInputError("A negative interactive point requires a positive box or point")
    return ImageRequest(
        options=options, path=_require_path(kind, input_path),
        output_dir=_require_path("output_dir", output_dir), overwrite=overwrite,
        save_union_mask=save_union_mask,
        frame_index=frame_index if video else None, prompt=prompt, box=box,
        box_label=box_label, points=points, point_labels=point_labels,
        threshold=confidence_threshold, resolution=resolution,
    )
