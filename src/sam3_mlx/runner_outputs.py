"""Publish a mask stack and its metadata together on the original pixel grid."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Protocol, cast

import numpy as np
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import output_targets, publish
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.outputs import artifact
from medmlx_core.timing import measure_stage

if TYPE_CHECKING:
    from sam3_mlx.model.sam3_image_processor import MaskBatches
    from sam3_mlx.runner_inputs import ImageRequest

type JsonValue = str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
# Return value of ``run``: output paths and artifact metadata by role, and the prediction record.
type RunResult = _RunResult[dict[str, JsonValue]]


MASKS_NAME = "masks.npy"
PREDICTION_NAME = "prediction.json"
UNION_NAME = "union_mask.png"


def _write_masks(path: Path, masks: np.ndarray | MaskBatches, union: np.ndarray | None) -> None:
    """Write a C-order NPY, accumulating the optional union while each block is resident."""
    if isinstance(masks, np.ndarray):
        np.save(path, masks, allow_pickle=False)
        if union is not None:
            np.any(masks, axis=0, out=union)
        return
    from sam3_mlx.mlx_runtime import to_numpy

    class _NpyFormat(Protocol):
        def write_array_header_1_0(self, fp: BinaryIO, d: dict[str, object]) -> None: ...

    write_header = cast(_NpyFormat, np.lib.format).write_array_header_1_0
    with path.open("wb") as stream:
        write_header(stream, {
            "descr": np.dtype(np.bool_).str, "fortran_order": False, "shape": masks.shape,
        })
        # The staging file becomes visible only after every group succeeds.
        try:
            for group in masks:
                with measure_stage("inference"):
                    host = to_numpy(group)[:, 0]
                host.tofile(stream)
                if union is not None:
                    union |= host.any(axis=0)
        except (ValueError, RuntimeError) as error:
            raise ModelExecutionError(f"sam3-mlx mask export failed: {error}") from error


def output_paths(
    case: ImageRequest, source: Path, frame_sources: tuple[Path, ...] = (),
) -> dict[str, Path]:
    """Validate output paths against the input and the overwrite policy."""
    names = {"mask": MASKS_NAME, "detections": PREDICTION_NAME}
    if case.save_union_mask:
        names["union_mask"] = UNION_NAME
    paths = output_targets(
        case.output_dir, names, overwrite=case.overwrite,
        inputs=(source, *frame_sources),
    )
    if paths["mask"].parent.resolve() == source:
        raise InvalidInputError("output_dir must differ from the input path")
    return paths


@contextmanager
def _output_lock(directory: Path) -> Generator[None]:
    """Prevent another runner from interleaving the mask and metadata replacements."""
    import fcntl

    try:
        directory.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        raise InvalidInputError(f"Cannot open output directory {directory}: {error}") from error
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InvalidInputError(f"Another run is writing to {directory}") from error
        except OSError as error:
            raise InvalidInputError(f"Cannot lock output directory {directory}: {error}") from error
        yield
    finally:
        os.close(descriptor)


def _write_union(path: Path, union: np.ndarray) -> None:
    """Store foreground as white on black, preserving the image's pixel grid."""
    from PIL import Image

    Image.fromarray(union).convert("L").save(path, format="PNG")


def write_prediction(
    directory: Path, case: ImageRequest, source: Path, masks: np.ndarray | MaskBatches,
    details: dict[str, JsonValue], frame_sources: tuple[Path, ...],
) -> RunResult:
    """Publish only the requested files, reporting each role and coordinate space."""
    with measure_stage("writing"), _output_lock(directory):
        # Other sessions can finish during inference, after the initial path check.
        paths = output_paths(case, source, frame_sources)
        artifacts = {
            "mask": artifact(kind="binary_mask", coordinate_space="pixel", labels=[]),
            "detections": artifact(kind="detection_set", coordinate_space="pixel"),
        }
        union = np.zeros(masks.shape[1:], dtype=np.bool_) if case.save_union_mask else None
        # The stack writer populates the union before publish stages the PNG.
        writes: dict[Path, Callable[[Path], object]] = {
            paths["mask"]: lambda path: _write_masks(path, masks, union),
        }
        if union is not None:
            details["save_union_mask"] = True
            artifacts["union_mask"] = artifact(
                kind="binary_mask", coordinate_space="pixel",
                grid_of="image_path" if case.frame_index is None else None,
                labels=[{"value": 255, "name": "foreground"}],
            )
            writes[paths["union_mask"]] = lambda path: _write_union(path, union)
        record = json.dumps(details, indent=2, sort_keys=True, allow_nan=False) + "\n"
        writes[paths["detections"]] = lambda path: path.write_text(record, encoding="utf-8")
        publish(writes)
    return {
        "outputs": {role: path.as_posix() for role, path in paths.items()},
        "artifacts": artifacts,
        "details": details,
    }
