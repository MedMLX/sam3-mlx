"""MedMLX runner for the sam3-mlx SAM 3 image API.

Built on ``build_sam3_image_model`` and ``Sam3Processor``. A chosen frame of an
image folder or video is read with the video frame store and segmented exactly
like an image, so it gets the same prompts, validation and outputs. There is no
tracking across frames.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)
from medmlx_core.files import PathLike
from medmlx_core.postprocess import binary_mask_slices
from medmlx_core.timing import measure_stage
from medmlx_core.weights import model_folder, weights_file, weights_revision

from sam3_mlx.model.prompt_state import PointInput, PointLabels, ProcessorState, fresh_prompt_state
from sam3_mlx.precision import PrecisionPolicy, check_matmul_precision, request_matmul_precision
from sam3_mlx.resolutions import DEFAULT_IMAGE_RESOLUTION
from sam3_mlx.runner_inputs import (
    ImageRequest,
    ModelOptions,
    PromptMode,
    model_options,
    refinement_request,
    validate_arguments,
)
from sam3_mlx.runner_outputs import (
    MASKS_NAME as MASKS_NAME,
)
from sam3_mlx.runner_outputs import (
    PREDICTION_NAME as PREDICTION_NAME,
)
from sam3_mlx.runner_outputs import (
    JsonValue,
    output_paths,
    write_prediction,
)
from sam3_mlx.runner_outputs import (
    RunResult as RunResult,
)

if TYPE_CHECKING:
    import mlx.core as mx
    from PIL import Image

    from sam3_mlx.model.interactive_image import InteractiveImage
    from sam3_mlx.model.sam3_image import Sam3Image
    from sam3_mlx.model.sam3_image_processor import MaskBatches, Sam3Processor

# Descriptor exposed through the ``medmlx.models`` entry point
# (``sam3 = "sam3_mlx.medmlx:MODEL"`` in pyproject.toml); ``run`` names the
# callable as ``module:function``.
MODEL: ModelDeclaration = {
    "id": "sam3",
    "label": "SAM 3 image segmentation",
    "task": "segmentation",
    "run": "sam3_mlx.medmlx:run",
    "cohort": "sam3_mlx.medmlx:load_model",
    "validate_arguments": "sam3_mlx.runner_inputs:validate_arguments",
    "summary": (
        "Segment an image or video frame. Grounding finds objects matching text, "
        "a box or a point. Interactive mode selects one object with a box or click."
    ),
    # Measured MLX peak, including weights, for one image at 1008 px with a few
    # detections; the network's share is the same from a 450x280 CT slice to a
    # 2560x2930 radiograph. Each detection's mask adds height*width bytes.
    "peak_memory_gb": 4.4,
    "example_arguments": {
        "image_path": "image.png",
        "prompt": "lesion",
        "output_dir": "sam3_out",
    },
}


def _load_input_image(
    path: Path, *, video: bool, frame_index: int,
) -> tuple[Image.Image, tuple[Path, ...]]:
    """Read 8-bit RGB pixels and identify folder inputs reachable outside the folder.

    Raises:
        InvalidInputError: Unreadable, oversized or high-bit-depth input, or a frame
            index past the end of the video.
        MissingDependencyError: A video file without the OpenCV extra.
    """
    from PIL.Image import DecompressionBombError

    from sam3_mlx import Sam3MlxUnsupportedError
    from sam3_mlx.model.io_utils import (
        EndOfVideo,
        LazyImageFolderFrames,
        load_video_frames,
        open_rgb_image,
    )

    try:
        if not video:
            return open_rgb_image(path), ()
        frames = load_video_frames(path)
        try:
            num_frames = len(frames)
            frame = frames[frame_index] if frame_index < num_frames else None
            sources: tuple[Path, ...] = ()
            if frame is not None and isinstance(frames, LazyImageFolderFrames):
                # The output folder cannot be the input folder. Replacing a
                # file elsewhere can still change any frame linked to it.
                selected = frames.frame_paths[frame_index].resolve()
                sources = (selected, *(p for p in frames.frame_paths if p.is_symlink()))
        finally:
            frames.close()
    except Sam3MlxUnsupportedError as error:
        raise MissingDependencyError(
            f"Reading the video file {path} requires OpenCV",
            extra="video",
            hint="Install sam3-mlx[video], or pass a folder of image frames.",
        ) from error
    except (OSError, ValueError, RuntimeError, DecompressionBombError, EndOfVideo) as error:
        kind = "video_path" if video else "image_path"
        raise InvalidInputError(f"Cannot read {kind} {path}: {error}") from error
    if frame is None:
        raise InvalidInputError(
            f"frame_index {frame_index} is out of range for {num_frames} frames in {path}"
        )
    return frame, sources


def _build_image_model(
    *, checkpoint_path: Path, precision: PrecisionPolicy, interactive_checkpoint: Path | None,
) -> Sam3Image | InteractiveImage:
    """Build the image model from a local checkpoint file at ``precision``."""
    from sam3_mlx.model_builder import build_interactive_image, build_sam3_image_model

    if interactive_checkpoint is not None:
        return build_interactive_image(checkpoint_path, interactive_checkpoint, precision)
    return build_sam3_image_model(
        checkpoint_path=checkpoint_path, precision=precision, load_from_HF=False,
    )


type _ImageKey = tuple[int, tuple[int, int], bytes]


@dataclass(frozen=True)
class _Selection:
    """Last published interactive request, its selected logits and replay boundaries."""

    case: ImageRequest
    key: _ImageKey
    logits: mx.array | None
    steps: tuple[tuple[int, bool], ...]


class _ImageCache:
    """One processor and the last unprompted encoding in a serial session."""

    def __init__(self) -> None:
        self.processor: Sam3Processor | None = None
        self.key: _ImageKey | None = None
        self.encoding: ProcessorState | None = None
        self.interactive: list[mx.array] | None = None
        self.selection: _Selection | None = None

    def for_image(
        self, image: Image.Image, resolution: int, previous: _Selection | None,
    ) -> _ImageCache:
        """Match decoded RGB pixels, including when a file changes in place."""
        # Hash the decoded pixels instead of retaining up to 64 MiB of raw bytes in RAM.
        key = None if image.width * image.height * 3 > 64 << 20 else (
            resolution, image.size, hashlib.sha256(image.tobytes()).digest(),
        )
        if previous is not None and key != previous.key:
            raise InvalidInputError("The image changed. Start a new selection with run().")
        if key != self.key:
            # Keep the last published prompt and its key until the new run succeeds.
            # If this run fails, a retry can re-encode the earlier image.
            self.encoding = None  # Release the old pyramid before encoding the next.
            self.interactive = None
            self.key = key
        return self if key is not None else _ImageCache()


def _interactive_mask(
    model: InteractiveImage, features: list[mx.array], case: ImageRequest, size: tuple[int, int],
    previous: _Selection | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, mx.array | None]:
    """Select the target mask and measure its half-open pixel box on the input grid."""
    width, height = size
    corners = None
    if case.box is not None:
        x, y, w, h = case.box
        corners = np.array([
            (x - w / 2) * width, (y - h / 2) * height,
            (x + w / 2) * width, (y + h / 2) * height,
        ], dtype=np.float32)
    points = labels = None
    if case.points:
        points = np.array([[x * width, y * height] for x, y in case.points], dtype=np.float32)
        labels = np.array(case.point_labels, dtype=np.int32)
    mask, scores, logits = model.best_mask(
        features, (height, width), box=corners, points=points, labels=labels,
        threshold=case.threshold, previous=previous.logits if previous is not None else None,
    )
    if mask is None or (bounds := binary_mask_slices(mask)) is None:
        return (
            np.empty((0, height, width), dtype=np.bool_),
            np.empty((0, 4), dtype=np.float32), scores[:0], None,
        )
    rows, columns = bounds
    box = np.array([[columns.start, rows.start, columns.stop, rows.stop]], dtype=np.float32)
    return mask[None], box, scores, logits


def _segment_image(
    *, model: Sam3Image, cache: _ImageCache,
    image: Image.Image, case: ImageRequest,
) -> tuple[np.ndarray | MaskBatches, np.ndarray, np.ndarray]:
    """Encode once, then ground the text, box and clicks together."""
    from sam3_mlx.mlx_runtime import to_numpy
    from sam3_mlx.model.sam3_image_processor import Sam3Processor

    if cache.processor is None or cache.processor.resolution != case.resolution:
        cache.processor = Sam3Processor(model, resolution=case.resolution)
    processor = cache.processor
    processor.confidence_threshold = case.threshold
    if cache.encoding is None:
        cache.encoding = processor.set_image(image)
    state = fresh_prompt_state(cache.encoding)
    if case.prompt is not None:
        state = processor.set_text_prompt(case.prompt, state, run_grounding=False)
    if case.box is not None:
        state = processor.add_geometric_prompt(
            case.box, case.box_label, state, run_grounding=False
        )
    if case.points:
        state = processor.add_point_prompt(
            case.points, case.point_labels, state, run_grounding=False
        )
    detection, = processor.predict_filtered(state)
    masks = detection.masks
    return (
        to_numpy(masks.dense())[:, 0] if masks.shape[0] <= masks.batch_size else masks,
        to_numpy(detection.boxes),
        to_numpy(detection.scores),
    )


def run(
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
) -> RunResult:
    """Segment one image, or one chosen frame of a video/image folder, with SAM 3.

    Supply exactly one of ``image_path`` or ``video_path`` and at least one
    text, box or point prompt. The model combines the prompts in one request.

    For ``video_path``, frame ``frame_index`` is read and segmented exactly like
    an image, with the same prompts and outputs plus frame-local object IDs; there
    is no tracking across frames. Call ``run`` again with a different
    ``frame_index`` for other frames. Image folders use the files with an image
    extension, skipping dot-files, in numeric order of the file stem or, when a
    stem is not an integer, in natural order of the file name (``slice_2``
    before ``slice_10``).

    ``weights_path`` is a local folder containing ``model.safetensors``. When
    omitted, the pinned ``mlx-community/sam3-image`` snapshot is downloaded
    through the shared MedMLX cache. Explicit weight paths retain their symlinks.
    Tensor compatibility is checked by the model loader; a conversion manifest
    is not required. The input is read before the weights are downloaded or the
    model is built.

    Returns ``outputs["mask"]`` (``masks.npy``: boolean ``(num_masks, height,
    width)``, one mask per detection at the input image or frame resolution) and
    ``outputs["detections"]`` (``prediction.json``: boxes as pixel
    ``[x0, y0, x1, y1]`` in that same frame, detection scores, frame-local
    ``object_ids`` for video input (``None`` for images), and the request
    metadata). ``details`` repeats the prediction metadata. Detections are
    those above ``confidence_threshold``. Existing output files are refused unless
    ``overwrite=True``.

    ``artifacts`` describes each output. ``mask`` is a ``binary_mask`` in
    ``pixel`` space (a plain array with no affine); each slice is one detected
    object and slices may overlap, so it is not a label map, and its label list
    is empty because detections carry scores rather than class names.
    ``detections`` is a ``detection_set`` in ``pixel`` space.
    With ``save_union_mask=True``, ``outputs["union_mask"]`` points to the PNG
    of all detections combined on the original pixel grid.

    Args:
        image_path: Pillow-readable 8-bit image. Omit when using ``video_path``.
        video_path: Image file, image folder or OpenCV-readable video from which
            to select a single frame. Video files require ``sam3-mlx[video]``.
            Omit when using ``image_path``.
        output_dir: Directory for ``masks.npy`` and ``prediction.json``.
        overwrite: Replace existing output files when true (default: False).
        prompt: Text describing the target. Requires grounding mode.
        box_cxcywh_normalized: [center_x, center_y, width, height] as fractions
            of image width and height. Values must be in [0, 1] with positive
            width and height.
        box_label: True for a foreground box or False for a background box.
            Interactive mode requires a foreground box if a box is supplied.
        point_xy_normalized: One [x, y] pair or a list of pairs. Coordinates
            are fractions of image width and height in [0, 1].
        point_label: True for foreground or False for background. Supply one
            boolean for all points or a list with one boolean per point.
        confidence_threshold: Keep scores strictly above this value in [0, 1]
            (default: 0.5).
        resolution: Square input size in pixels, a positive multiple of 14.
            Interactive mode requires the default size of 1008.
        frame_index: Nonnegative frame index for ``video_path`` (default: 0).
        weights_path: Folder containing ``model.safetensors``;
            None downloads the model automatically through MedMLX.
        precision: ``"fp32"`` (default), ``"tf32"`` (M5 or later; float32
            products on the neural accelerators, for every MLX model in the
            process) or ``"bf16"``.
        mode: ``"grounding"`` finds matching objects. ``"interactive"`` selects
            one object with a positive box or click at resolution 1008. Further
            clicks can include or exclude regions. Text requires grounding.
            Interactive scores are predicted IoU. A click alone selects the
            highest scoring candidate. Empty masks and scores at or below the
            threshold return zero detections. The box covers all foreground
            pixels with exclusive right and bottom edges.
        interactive_weights_path: Optional interactive head folder containing
            ``model.safetensors``. Interactive mode downloads it on first use.
        save_union_mask: Also write ``union_mask.png`` with 255 for any detected
            foreground pixel and 0 elsewhere. The individual masks are unchanged.

    Raises:
        InvalidInputError: Missing, malformed, unreadable or high-bit-depth
            inputs, a ``frame_index`` past the last frame, existing outputs
            without ``overwrite``, an unknown ``precision``, or one the process
            cannot run (``"tf32"`` before M5, or after MLX fixed full FP32).
        AssetNotReadyError: An explicit ``weights_path`` that does not
            exist, or a checkpoint that fails to load.
        MissingDependencyError: MLX or its Metal device is unavailable, or a
            video file needs OpenCV (the ``sam3-mlx[video]`` extra).
        ModelExecutionError: Inference failed or returned non-finite values.
    """
    case = validate_arguments(
        image_path=image_path, video_path=video_path, output_dir=output_dir, overwrite=overwrite,
        prompt=prompt, box_cxcywh_normalized=box_cxcywh_normalized, box_label=box_label,
        point_xy_normalized=point_xy_normalized, point_label=point_label,
        confidence_threshold=confidence_threshold, resolution=resolution, frame_index=frame_index,
        mode=mode, precision=precision, weights_path=weights_path,
        interactive_weights_path=interactive_weights_path, save_union_mask=save_union_mask,
    )
    return _run_case(case)


@dataclass(frozen=True)
class _Loaded:
    """Weights and their provenance at the time the model was loaded."""

    model: Sam3Image | InteractiveImage
    options: ModelOptions
    checkpoint: Path
    revision: str | None
    interactive_checkpoint: Path | None
    interactive_revision: str | None


def _load(options: ModelOptions) -> _Loaded:
    """Resolve both checkpoints once, honoring locally supplied folders."""
    from medmlx_core.runtime import import_mlx

    with measure_stage("loading"):
        directory = None if options.weights_path is None else model_folder(
            "sam3", options.weights_path
        )
        request_matmul_precision(options.precision)
        import_mlx()
        check_matmul_precision(options.precision)
        from sam3_mlx.model_builder import INTERACTIVE_WEIGHTS_ID

        head = None
        if options.mode == "interactive":
            head = weights_file(
                INTERACTIVE_WEIGHTS_ID, options.interactive_weights_path, "model.safetensors",
            )
        checkpoint = weights_file("sam3", directory, "model.safetensors")
        try:
            model = _build_image_model(
                checkpoint_path=checkpoint,
                precision=options.precision,
                interactive_checkpoint=head,
            )
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            raise AssetNotReadyError(
                f"sam3-mlx checkpoint could not be loaded: {error}",
                reason="checkpoint load failed",
                hint="Retry the download or pass a complete weights folder.",
            ) from error
        return _Loaded(
            model, options, checkpoint, weights_revision(checkpoint.parent),
            head, weights_revision(head.parent) if head is not None else None,
        )


class Sam3Model:
    """Serial file runner with resident weights and one reusable image encoding.

    Create it with :func:`load_model`. Each request reads the input again. Only
    matching RGB pixels, dimensions and model resolution reuse the image features.
    Each ``run`` starts a new prompt. Only ``refine`` uses the previous selection.
    """

    def __init__(self, loaded: _Loaded) -> None:
        self._lock = Lock()
        self._loaded: _Loaded | None = loaded
        self._cache = _ImageCache()

    def run(
        self,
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
        save_union_mask: bool = False,
    ) -> RunResult:
        """Segment one image or frame using the prompts and outputs of :func:`run`."""
        with self._lock:
            if self._loaded is None:
                raise RuntimeError("SAM 3 model is closed")
            options = self._loaded.options
            case = validate_arguments(
                image_path=image_path, video_path=video_path, output_dir=output_dir,
                overwrite=overwrite, prompt=prompt, box_cxcywh_normalized=box_cxcywh_normalized,
                box_label=box_label, point_xy_normalized=point_xy_normalized,
                point_label=point_label, confidence_threshold=confidence_threshold,
                resolution=resolution, frame_index=frame_index, mode=options.mode,
                precision=options.precision, save_union_mask=save_union_mask,
            )
            return _run_case(case, self._loaded, self._cache)

    def refine(
        self,
        *,
        point_xy_normalized: PointInput,
        point_label: PointLabels = True,
        output_dir: PathLike,
        overwrite: bool = False,
    ) -> RunResult:
        """Add clicks to the last interactive selection on the same image or frame.

        Keeps the original box, clicks, threshold and PNG setting. A nonempty prior mask
        supplies its selected model-grid logits. After an empty prediction,
        only the accumulated prompts guide the next edit. The decoded image
        must still match the cached pixels (at most 64 MiB of RGB).

        Raises:
            RuntimeError: The model is closed or has no cached interactive selection.
            InvalidInputError: The image changed or the new clicks are invalid.
        """
        with self._lock:
            if self._loaded is None:
                raise RuntimeError("SAM 3 model is closed")
            previous = self._cache.selection
            if previous is None:
                raise RuntimeError(
                    "Call run() in interactive mode on an image up to 64 MiB decoded "
                    "before refine()."
                )
            case = refinement_request(
                previous.case, point_xy_normalized=point_xy_normalized, point_label=point_label,
                output_dir=output_dir, overwrite=overwrite,
            )
            return _run_case(case, self._loaded, self._cache, previous=previous)

    def close(self) -> None:
        """Release the weights, cached features and MLX's freed buffers.

        Subsequent runs raise RuntimeError.
        """
        with self._lock:
            if self._loaded is None:
                return
            self._cache = _ImageCache()
            self._loaded = None
            import mlx.core as mx

            mx.clear_cache()

    def __enter__(self) -> Sam3Model:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def load_model(
    *, weights_path: PathLike | None = None, precision: PrecisionPolicy = "fp32",
    mode: PromptMode = "grounding", interactive_weights_path: PathLike | None = None,
) -> Sam3Model:
    """Load SAM 3 once for repeated file requests or a MedMLX cohort.

    Use the returned model as a context manager or call its ``close()`` method.
    Weights, precision and prompt mode stay fixed for the session.
    """
    options = model_options(
        mode=mode, precision=precision, weights_path=weights_path,
        interactive_weights_path=interactive_weights_path,
    )
    return Sam3Model(_load(options))


def _run_case(
    case: ImageRequest, loaded: _Loaded | None = None, cache: _ImageCache | None = None,
    *, previous: _Selection | None = None,
) -> RunResult:
    """Check paths and decode before a one-shot load, then publish the requested outputs."""
    video = case.frame_index is not None
    location = case.path.expanduser().absolute()
    source = location.resolve()
    if not (source.exists() if video else source.is_file()):
        kind = "video_path" if video else "image_path"
        raise InvalidInputError(f"{kind} not found: {source}")
    paths = output_paths(case, source)
    session = cache
    with measure_stage("preprocessing"):
        image, frame_sources = _load_input_image(
            source, video=video, frame_index=case.frame_index or 0
        )
        if frame_sources:
            output_paths(case, source, frame_sources)
        cache = _ImageCache() if cache is None else cache.for_image(
            image, case.resolution, previous,
        )
    if loaded is None:
        loaded = _load(case.options)
    from sam3_mlx.model.interactive_image import InteractiveImage

    logits = None
    try:
        with measure_stage("inference"):
            if isinstance(loaded.model, InteractiveImage):
                if cache.interactive is None:
                    cache.interactive = loaded.model.encode(image)
                masks, boxes_px, scores, logits = _interactive_mask(
                    loaded.model, cache.interactive, case, image.size, previous,
                )
            else:
                masks, boxes_px, scores = _segment_image(
                    model=loaded.model, cache=cache, image=image, case=case,
                )
    except (ValueError, RuntimeError, KeyError) as error:
        raise ModelExecutionError(f"sam3-mlx inference failed: {error}") from error

    if not np.isfinite(boxes_px).all() or not np.isfinite(scores).all():
        raise ModelExecutionError("sam3-mlx returned non-finite boxes or scores")

    num_detections, height, width = (int(size) for size in masks.shape)
    box = case.box
    points: JsonValue = None
    labels: JsonValue = None
    if len(case.points) == 1:
        points, labels = list(case.points[0]), case.point_labels[0]
    elif case.points:
        points, labels = [list(point) for point in case.points], list(case.point_labels)
    details: dict[str, JsonValue] = {
        "backend": "mlx",
        "input_kind": "video" if video else "image",
        "input_path": source.as_posix(),
        "frame_index": case.frame_index,
        "prompt": case.prompt,
        "box_cxcywh_normalized": None if box is None else list(box),
        "box_label": case.box_label if box is not None else None,
        "point_xy_normalized": points,
        "point_label": labels,
        "confidence_threshold": case.threshold,
        "resolution": case.resolution,
        "precision": loaded.options.precision,
        "checkpoint_path": loaded.checkpoint.as_posix(),
        "weights_revision": loaded.revision,
        "num_detections": num_detections,
        "mask_height": height,
        "mask_width": width,
        "boxes_xyxy": boxes_px.tolist(),
        "scores": scores.tolist(),
        "object_ids": list(range(num_detections)) if video else None,
    }
    steps: tuple[tuple[int, bool], ...] = ()
    if loaded.interactive_checkpoint is not None:
        details.update({
            "mode": "interactive",
            "score_type": "predicted_iou",
            "interactive_checkpoint_path": loaded.interactive_checkpoint.as_posix(),
            "interactive_weights_revision": loaded.interactive_revision,
        })
        if previous is not None:
            steps = (*previous.steps, (len(previous.case.points), previous.logits is not None))
            details["refinements"] = [
                {"previous_clicks": count, "used_mask": used} for count, used in steps
            ]
    result = write_prediction(paths["mask"].parent, case, source, masks, details, frame_sources)
    # A failed write must leave the last published target available for another edit.
    if session is not None and loaded.interactive_checkpoint is not None:
        session.selection = (
            _Selection(replace(case, path=location), cache.key, logits, steps)
            if cache.key is not None else None
        )
    return result


__all__ = ["MODEL", "Sam3Model", "load_model", "run"]
