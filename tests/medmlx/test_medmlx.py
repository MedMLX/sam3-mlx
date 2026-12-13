"""MedMLX entry-point, lazy-import, input-safety, and end-to-end runner tests."""

from __future__ import annotations

from tests._images import chest_frame

import inspect
import json
import subprocess
import sys
import warnings
from importlib.metadata import entry_points
from pathlib import Path
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
import medmlx_core.weights as core_weights
import pytest
from medmlx_core.errors import (
    AssetNotReadyError,
    InvalidInputError,
    MissingDependencyError,
    ModelExecutionError,
)
from medmlx_core.outputs import validate_outputs
from medmlx_core.testing import MaskFixture, assert_provider_outputs
from medmlx_core.timing import collect_stages
from PIL import Image

from sam3_mlx import medmlx
from tests._paths import MEDICAL_FIXTURE_ROOT

if TYPE_CHECKING:
    from sam3_mlx.model.sam3_image import Sam3Image

def test_automatic_weights_use_published_bundle() -> None:
    """Resolve the runner's model ID to the native checkpoint repository."""
    from medmlx_core.weights import weights_repo

    assert weights_repo("sam3") == "mlx-community/sam3-image"


@pytest.fixture(autouse=True)
def local_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep runner tests offline while exercising the folder-to-file boundary."""
    directory = tmp_path / "weights"
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"synthetic checkpoint")
    (directory / ".medmlx-revision").write_text("a" * 40)

    def cached(model_id: str) -> Path:
        """Return a fixture folder for the registered model ID."""
        assert model_id == "sam3"
        return directory

    monkeypatch.setattr(core_weights, "weights_dir", cached)
    return directory


@pytest.fixture
def image_path(tmp_path: Path) -> str:
    """Create an RGB input from the sourced chest X-ray."""
    path = tmp_path / "scan.png"
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as image:
        image.convert("RGB").resize((30, 40)).save(path)
    return str(path)


@pytest.fixture
def video_path(tmp_path: Path) -> str:
    """Create a short frame sequence from a sourced chest X-ray."""
    folder = tmp_path / "frames"
    folder.mkdir()
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as image:
        frame = image.convert("RGB").resize((40, 50))
        for index in range(2):
            frame.save(folder / f"{index:05d}.jpg")
    return str(folder)


@pytest.fixture
def output_dir(tmp_path: Path) -> str:
    """Return an unused fixture output path."""
    return str(tmp_path / "out")


def test_entry_point_declaration_signature_and_lazy_public_api() -> None:
    """Verify the registered runner signature and lazy package imports."""
    declared = entry_points(group="medmlx.models", name="sam3")
    assert len(declared) == 1
    assert next(iter(declared)).load() is medmlx.MODEL
    assert set(medmlx.MODEL) == {
        "id",
        "label",
        "task",
        "run",
        "cohort",
        "validate_arguments",
        "summary",
        "peak_memory_gb",
        "example_arguments",
    }
    assert medmlx.MODEL["id"] == "sam3"
    assert medmlx.MODEL["task"] == "segmentation"
    assert medmlx.MODEL.get("run") == "sam3_mlx.medmlx:run"

    parameters = inspect.signature(medmlx.run).parameters
    assert list(parameters) == [
        "image_path",
        "video_path",
        "output_dir",
        "overwrite",
        "prompt",
        "box_cxcywh_normalized",
        "box_label",
        "point_xy_normalized",
        "point_label",
        "confidence_threshold",
        "resolution",
        "frame_index",
        "weights_path",
        "precision",
        "mode",
        "interactive_weights_path",
        "save_union_mask",
    ]
    assert all(item.kind is inspect.Parameter.KEYWORD_ONLY for item in parameters.values())
    assert parameters["overwrite"].default is False

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class BlockModels:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mlx', 'torch', 'monai'}:
            raise ImportError(f'blocked model framework: {fullname}')
sys.meta_path.insert(0, BlockModels())
import sam3_mlx
from sam3_mlx import medmlx
from sam3_mlx.runner_inputs import validate_arguments
assert medmlx.MODEL['id'] == 'sam3'
assert sam3_mlx.run is medmlx.run
validate_arguments(image_path="input.png", output_dir="out", mode="interactive",
                   point_xy_normalized=[0.5, 0.5])
assert not {'mlx', 'torch', 'monai'} & {n.split('.')[0] for n in sys.modules}
""",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


class _RunInputs(TypedDict):
    image_path: str
    output_dir: str
    prompt: str
    box_cxcywh_normalized: list[float]


@pytest.fixture
def arguments(image_path: str, output_dir: str) -> _RunInputs:
    """Provide a valid image request with text and box prompts."""
    return {
        "image_path": image_path,
        "output_dir": output_dir,
        "prompt": "lesion",
        "box_cxcywh_normalized": [0.3, 0.3, 0.2, 0.2],
    }


@pytest.mark.parametrize(
    "request_kind",
    ["image-and-video", "neither", "no-prompt", "image-frame-index"],
)
def test_conflicting_or_incomplete_requests_are_rejected(
    image_path: str, video_path: str, output_dir: str, request_kind: str
) -> None:
    """Reject input and prompt combinations before touching the output folder."""
    run = cast("Callable[..., object]", medmlx.run)
    cases: dict[str, dict[str, object]] = {
        "image-and-video": {"image_path": image_path, "video_path": video_path, "prompt": "lesion"},
        "neither": {"prompt": "lesion"},
        "no-prompt": {"image_path": image_path},
        "image-frame-index": {"image_path": image_path, "prompt": "lesion", "frame_index": 1},
    }
    arguments = cases[request_kind]
    with pytest.raises(InvalidInputError):
        run(output_dir=output_dir, **arguments)
    assert not Path(output_dir).exists()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("prompt", ""),  # empty
        ("overwrite", "no"),  # wrong type
        ("save_union_mask", "no"),
        ("box_cxcywh_normalized", [0.1, 0.1, 0.1]),  # wrong length
        ("box_cxcywh_normalized", [1.5, 0.1, 0.1, 0.1]),  # outside the normalized range
        ("box_cxcywh_normalized", [0.1, 0.1, 0.0, 0.1]),  # degenerate box
        ("box_cxcywh_normalized", [0.5, 0.5, 1e-50, 0.1]),  # rounds to zero in FP32
        ("box_cxcywh_normalized", [0.5, 0.5, 1.5, 0.2]),  # width outside the normalized range
        ("box_cxcywh_normalized", [0.5, 0.5, 0.2, float("nan")]),  # not finite
        ("confidence_threshold", True),  # bool is not a number
        ("confidence_threshold", 10**400),  # reject before narrowing to float
        ("resolution", 10),  # not a multiple of the patch size
        ("frame_index", -1),  # negative index
        ("image_path", ""),
        ("image_path", 0),
        ("output_dir", " "),
        ("weights_path", ""),
        ("point_xy_normalized", b"\x01\x00"),
        ("point_xy_normalized", []),
        ("point_xy_normalized", [[0.1, 0.2], [0.4]]),
        ("point_xy_normalized", [[0.5, 0.1], [float("inf"), 0.2]]),
        ("point_label", [True]),
        ("mode", "unknown"),
        ("mode", "interactive"),  # incompatible text prompt
        ("interactive_weights_path", "unused"),
        ("precision", "fp16"),
    ],
)
def test_bad_controls_are_rejected_before_touching_the_filesystem_or_mlx(
    arguments: _RunInputs,
    name: str,
    value: object,
) -> None:
    """Reject invalid controls before file or native runtime access."""
    cast("dict[str, object]", arguments)[name] = value
    with pytest.raises(InvalidInputError):
        medmlx.run(**arguments)
    assert not Path(arguments["output_dir"]).exists()


@pytest.mark.parametrize("labels", [[True], [True, 0], [False, False], [True, "false"]])
def test_clicks_need_matching_boolean_labels_and_a_positive_target(
    labels: object, tmp_path: Path,
) -> None:
    request = cast(Callable[..., object], medmlx.run)
    with pytest.raises(InvalidInputError, match="point"):
        request(
            image_path=tmp_path / "missing.png", output_dir=tmp_path / "out", mode="interactive",
            point_xy_normalized=[[0.25, 0.5], [0.75, 0.55]], point_label=labels,
        )


def test_missing_image_or_video_path_raises_invalid_input(output_dir: str, tmp_path: Path) -> None:
    """Report missing image and video inputs as input errors."""
    missing = tmp_path / "missing.png"
    with pytest.raises(InvalidInputError):
        medmlx.run(image_path=str(missing), output_dir=output_dir, prompt="lesion")
    assert not Path(output_dir).exists()
    missing_dir = tmp_path / "missing_frames"
    with pytest.raises(InvalidInputError):
        medmlx.run(video_path=str(missing_dir), output_dir=output_dir, prompt="lesion")
    assert not Path(output_dir).exists()


def test_missing_weights_folder_raises_asset_not_ready_before_mlx(
    image_path: str, output_dir: str, tmp_path: Path
) -> None:
    """Report a missing explicit weights folder before loading MLX."""
    missing_checkpoint = tmp_path / "missing.safetensors"
    with pytest.raises(AssetNotReadyError) as error:
        medmlx.run(
            image_path=image_path,
            output_dir=output_dir,
            prompt="lesion",
            weights_path=str(missing_checkpoint),
        )
    assert error.value.reason and error.value.hint
    assert not Path(output_dir).exists()


def test_default_download_failure_is_asset_not_ready(
    image_path: str, output_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report a failed default download without creating prediction output."""
    def unavailable(_model_id: str) -> Path:
        """Simulate a download failure reported by the shared core."""
        raise AssetNotReadyError("Could not download SAM 3", hint="Retry or pass local weights")

    monkeypatch.setattr(core_weights, "weights_dir", unavailable)
    with pytest.raises(AssetNotReadyError) as error:
        medmlx.run(image_path=image_path, output_dir=output_dir, prompt="lesion")
    assert error.value.hint
    assert not Path(output_dir).exists()


def test_symlinked_checkpoint_keeps_its_safetensors_name(
    image_path: str, output_dir: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass a symlinked checkpoint by its visible safetensors path."""
    blob = tmp_path / "blobs" / "0ad4c3f4"
    blob.parent.mkdir()
    blob.write_bytes(b"")
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.symlink_to(blob)
    received: list[Path | None] = []

    def fake_build_image_model(*, checkpoint_path: Path | None, **_: object) -> Sam3Image:
        """Capture the checkpoint path passed to the model builder."""
        received.append(checkpoint_path)
        raise ValueError("stop after checkpoint resolution")

    monkeypatch.setattr(medmlx, "_build_image_model", fake_build_image_model)
    with pytest.raises(AssetNotReadyError):
        medmlx.run(
            image_path=image_path,
            output_dir=output_dir,
            prompt="lesion",
            weights_path=str(tmp_path),
        )
    assert received == [checkpoint]


@pytest.mark.parametrize("filename", [medmlx.MASKS_NAME, "union_mask.png"])
def test_output_collision_with_input_is_rejected(tmp_path: Path, filename: str) -> None:
    """Reject output paths that would replace the input image."""
    colliding_image = tmp_path / filename
    chest_frame((3, 5)).save(colliding_image, format="PNG")
    with pytest.raises(InvalidInputError):
        medmlx.run(
            image_path=str(colliding_image),
            output_dir=str(tmp_path),
            prompt="lesion",
            save_union_mask=True,
            overwrite=True,
        )


@pytest.mark.parametrize("frame_index", [0, 1])
def test_folder_frame_linked_to_an_output_is_protected(tmp_path: Path, frame_index: int) -> None:
    """An overwrite must preserve linked frames even when the user selected another frame."""
    source = tmp_path / "union_mask.png"
    chest_frame((30, 40)).save(source)
    before = source.read_bytes()
    folder = tmp_path / "frames"
    folder.mkdir()
    chest_frame((30, 40)).save(folder / "0.png")
    (folder / "1.png").symlink_to(source)
    with pytest.raises(InvalidInputError, match="replace input"):
        medmlx.run(
            video_path=folder, frame_index=frame_index, output_dir=tmp_path, prompt="lungs",
            overwrite=True, save_union_mask=True,
        )
    assert source.read_bytes() == before


def test_missing_mlx_raises_the_shared_dependency_error(
    image_path: str, output_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Propagate the shared error when the native runtime is unavailable."""
    from medmlx_core import runtime

    def unavailable() -> None:
        """Raise a synthetic missing-Metal dependency error."""
        raise MissingDependencyError("Metal unavailable", hint="Run on Apple Silicon")

    monkeypatch.setattr(runtime, "import_mlx", unavailable)
    with pytest.raises(MissingDependencyError):
        medmlx.run(image_path=image_path, output_dir=output_dir, prompt="lesion")
    assert not Path(output_dir).exists()


@pytest.mark.parametrize("video", [False, True])
def test_checkpoint_load_failures_become_asset_not_ready(
    image_path: str,
    video_path: str,
    output_dir: str,
    monkeypatch: pytest.MonkeyPatch,
    video: bool,
) -> None:
    """Translate checkpoint loading errors into asset errors."""
    def broken_image(**_kwargs: object) -> Sam3Image:
        """Raise a synthetic checkpoint mismatch."""
        raise ValueError("checkpoint tensor mismatch")

    monkeypatch.setattr(medmlx, "_build_image_model", broken_image)
    with pytest.raises(AssetNotReadyError):
        if video:
            medmlx.run(video_path=video_path, output_dir=output_dir, prompt="lesion")
        else:
            medmlx.run(image_path=image_path, output_dir=output_dir, prompt="lesion")
    assert not Path(output_dir).exists()


def _stub_image_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace image model construction for runner contract tests."""
    def fake_build(**_kwargs: object) -> object:
        """Return an inert model stand-in."""
        return object()

    monkeypatch.setattr(medmlx, "_build_image_model", fake_build)


@pytest.mark.parametrize("failure", ["exception", "non-finite"])
def test_inference_failures_become_model_execution_errors(
    image_path: str, output_dir: str, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Translate model errors and nonfinite predictions before output publication."""
    _stub_image_model(monkeypatch)

    def broken_segment(**_kwargs: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raise or return a synthetic prediction with nonfinite values."""
        if failure == "exception":
            raise ValueError("backbone produced an incompatible shape")
        masks = np.zeros((1, 1, 3, 3), dtype=bool)
        boxes = np.array([[0.0, 0.0, 1.0, float("nan")]], dtype=np.float32)
        return masks, boxes, np.array([0.5], dtype=np.float32)

    monkeypatch.setattr(medmlx, "_segment_image", broken_segment)
    with pytest.raises(ModelExecutionError):
        medmlx.run(image_path=image_path, output_dir=output_dir, prompt="lesion")
    assert not Path(output_dir).exists()


def _fake_image_outputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic mask, box, and score outputs."""
    masks = np.zeros((2, 4, 6), dtype=bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True
    boxes = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 5.0, 3.0]], dtype=np.float32)
    scores = np.array([0.9, 0.3], dtype=np.float32)
    return masks, boxes, scores


def test_another_writer_cannot_lose_its_results_during_inference(
    image_path: str, output_dir: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither a late non-overwriting run nor an overlapping writer may split the pair."""
    import fcntl
    import os

    _stub_image_model(monkeypatch)
    target = Path(output_dir)
    paths = (target / medmlx.MASKS_NAME, target / medmlx.PREDICTION_NAME)

    def competing_run(**_kwargs: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not target.exists():
            target.mkdir()
            for path in paths:
                path.write_bytes(b"another run")
        return _fake_image_outputs()

    monkeypatch.setattr(medmlx, "_segment_image", competing_run)
    with pytest.raises(InvalidInputError, match="overwrite"):
        medmlx.run(image_path=image_path, prompt="lungs", output_dir=target)
    descriptor = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        with pytest.raises(InvalidInputError, match="writing"):
            medmlx.run(image_path=image_path, prompt="lungs", output_dir=target, overwrite=True)
    finally:
        os.close(descriptor)
    assert all(path.read_bytes() == b"another run" for path in paths)
    result = medmlx.run(image_path=image_path, prompt="lungs", output_dir=target, overwrite=True)
    assert json.loads(paths[1].read_bytes()) == result["details"]
    np.testing.assert_array_equal(np.load(paths[0]), _fake_image_outputs()[0])


@pytest.mark.parametrize("automatic", [True, False])
def test_existing_outputs_are_preserved_then_replaced_with_overwrite(
    image_path: str, output_dir: str, monkeypatch: pytest.MonkeyPatch,
    local_weights: Path, automatic: bool,
) -> None:
    """Preserve existing files and report the selected checkpoint revision."""
    if not automatic:
        def unexpected_download(_model_id: str) -> Path:
            """Reject an automatic download for an explicit weights folder."""
            raise AssertionError("Explicit weights must not trigger a download")

        monkeypatch.setattr(core_weights, "weights_dir", unexpected_download)
    _stub_image_model(monkeypatch)

    def fake_segment(**_kwargs: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return deterministic image prediction outputs."""
        return _fake_image_outputs()

    monkeypatch.setattr(medmlx, "_segment_image", fake_segment)
    output = Path(output_dir)
    output.mkdir()
    sentinel = output / medmlx.MASKS_NAME
    sentinel.write_bytes(b"preserve me")
    with pytest.raises(InvalidInputError):
        medmlx.run(image_path=image_path, output_dir=output_dir, prompt="lesion")
    assert sentinel.read_bytes() == b"preserve me"

    result = medmlx.run(
        image_path=image_path, output_dir=output_dir, prompt="lesion", overwrite=True,
        weights_path=None if automatic else str(local_weights),
    )
    assert set(result["outputs"]) == {"mask", "detections"}
    for path_str in result["outputs"].values():
        path = Path(path_str)
        assert path.is_absolute() and path.parent == output
    _, artifacts = validate_outputs(cast("dict[str, object]", result))
    assert artifacts["mask"]["kind"] == "binary_mask"
    assert artifacts["mask"]["coordinate_space"] == "pixel"
    assert artifacts["mask"].get("labels") == []
    assert artifacts["mask"].get("grid_of") is None
    assert artifacts["detections"]["kind"] == "detection_set"
    assert artifacts["detections"]["coordinate_space"] == "pixel"
    masks = np.load(result["outputs"]["mask"], allow_pickle=False)
    assert masks.shape == (2, 4, 6) and masks.dtype == np.bool_
    assert masks[0, 0, 0] and masks[1, 1, 1]
    prediction = json.loads(Path(result["outputs"]["detections"]).read_text(encoding="utf-8"))
    assert prediction == result["details"]
    assert result["details"]["weights_revision"] == "a" * 40
    assert prediction["num_detections"] == 2
    assert prediction["boxes_xyxy"] == [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 5.0, 3.0]]
    assert prediction["input_kind"] == "image"
    assert prediction["object_ids"] is None
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert not any(path.name.startswith(".sam3-mlx-") for path in output.iterdir())


def _require_metal() -> None:
    """Skip the native test when a subprocess cannot initialize Metal."""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from medmlx_core.errors import MissingDependencyError
from medmlx_core.runtime import import_mlx
try:
    import_mlx()
except MissingDependencyError as error:
    print(error)
    sys.exit(77)
""",
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 77:
        pytest.skip(probe.stdout.strip())
    probe.check_returncode()


def _tiny_image_model() -> Sam3Image:
    """Build a small seeded image model for native forward tests."""
    import mlx.core as mx

    from sam3_mlx.model_builder import build_sam3_image_model

    mx.random.seed(20261012)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_sam3_image_model(load_from_HF=False)


def test_seeded_small_model_runs_a_real_image_forward_pass(
    image_path: str, output_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real (checkpoint-free, seeded) forward pass through the full image graph."""
    _require_metal()
    model = _tiny_image_model()

    def fake_build_image_model(**_kwargs: object) -> Sam3Image:
        """Provide the small native image model to the runner."""
        return model

    monkeypatch.setattr(medmlx, "_build_image_model", fake_build_image_model)

    result = medmlx.run(
        image_path=image_path,
        output_dir=output_dir,
        prompt="lesion",
        box_cxcywh_normalized=[0.5, 0.5, 0.4, 0.4],
        point_xy_normalized=[0.3, 0.3],
        confidence_threshold=0.0,
        resolution=336,
    )
    assert_provider_outputs(result, roles={"mask", "detections"}, masks={
        "mask": MaskFixture(Path(image_path), {}, None),
    })
    masks = np.load(result["outputs"]["mask"], allow_pickle=False)
    assert masks.dtype == np.bool_ and masks.shape[1:] == (40, 30)
    assert masks.shape[0] > 0
    prediction = json.loads(Path(result["outputs"]["detections"]).read_text(encoding="utf-8"))
    assert prediction["input_kind"] == "image"
    assert prediction["prompt"] == "lesion"
    assert prediction["box_cxcywh_normalized"] == [0.5, 0.5, 0.4, 0.4]
    assert prediction["point_xy_normalized"] == [0.3, 0.3]
    assert prediction["num_detections"] == masks.shape[0]
    assert len(prediction["boxes_xyxy"]) == masks.shape[0]
    assert len(prediction["scores"]) == masks.shape[0]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_batched_output_matches_dense_masks_and_preserves_files_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short final group keeps query order and a failed group never replaces a good run."""
    from sam3_mlx.mlx_runtime import to_numpy
    from sam3_mlx.model.sam3_image_processor import MaskBatches, Sam3Processor

    _require_metal()
    model = _tiny_image_model()
    def seeded_model(**_: object) -> Sam3Image:
        return model

    monkeypatch.setattr(medmlx, "_build_image_model", seeded_model)
    image = tmp_path / "image.png"
    chest_frame((383, 293)).save(image)
    processor = Sam3Processor(model, resolution=168, confidence_threshold=0.0)
    state = processor.set_text_prompt("lungs", processor.set_image(image))
    expected = to_numpy(state["masks"], dtype=np.bool_)[:, 0]
    assert expected.shape[0] * 4 * 383 * 293 > processor.mask_batch_bytes
    output = tmp_path / "output"
    result = medmlx.run(
        image_path=image, output_dir=output, prompt="lungs",
        resolution=168, confidence_threshold=0.0, save_union_mask=True,
    )
    masks, record = (Path(result["outputs"][key]) for key in ("mask", "detections"))
    np.testing.assert_array_equal(np.load(masks, allow_pickle=False), expected)
    union = Path(result["outputs"]["union_mask"])
    artifact = result["artifacts"]["union_mask"]
    assert artifact.get("grid_of") == "image_path"
    assert artifact.get("labels") == [{"value": 255, "name": "foreground"}]
    with Image.open(union) as packed:
        assert packed.mode == "L" and packed.size == (383, 293)
        np.testing.assert_array_equal(np.asarray(packed), expected.any(axis=0) * 255)
    original_union = union.read_bytes()
    original = record.read_bytes()

    batches = MaskBatches.__iter__

    def interrupted(stack: MaskBatches) -> Iterator[object]:
        yield next(batches(stack))
        raise RuntimeError("Interrupted resize")

    monkeypatch.setattr(MaskBatches, "__iter__", interrupted)
    with pytest.raises(ModelExecutionError, match="Interrupted resize"):
        medmlx.run(
            image_path=image, output_dir=output, prompt="bone",
            resolution=168, confidence_threshold=0.0, overwrite=True, save_union_mask=True,
        )
    np.testing.assert_array_equal(np.load(masks, allow_pickle=False), expected)
    assert record.read_bytes() == original
    assert union.read_bytes() == original_union


def test_seeded_small_model_runs_a_real_video_frame_forward_pass(
    video_path: str, output_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real (checkpoint-free, seeded) forward pass on one frame of an image folder."""
    _require_metal()
    model = _tiny_image_model()

    def fake_build_image_model(**_kwargs: object) -> Sam3Image:
        """Provide the small native image model to the runner."""
        return model

    monkeypatch.setattr(medmlx, "_build_image_model", fake_build_image_model)

    result = medmlx.run(
        video_path=video_path,
        output_dir=output_dir,
        prompt="lesion",
        point_xy_normalized=[0.3, 0.3],
        confidence_threshold=0.0,
        resolution=336,
        frame_index=1,
        save_union_mask=True,
    )
    masks = np.load(result["outputs"]["mask"], allow_pickle=False)
    assert masks.dtype == np.bool_ and masks.shape[1:] == (50, 40)
    assert masks.shape[0] > 0
    with Image.open(result["outputs"]["union_mask"]) as union:
        np.testing.assert_array_equal(np.asarray(union), masks.any(axis=0) * 255)
    assert result["artifacts"]["union_mask"].get("grid_of") is None
    prediction = json.loads(Path(result["outputs"]["detections"]).read_text(encoding="utf-8"))
    assert prediction["input_kind"] == "video"
    assert prediction["frame_index"] == 1
    assert prediction["object_ids"] == list(range(masks.shape[0]))


def test_video_frame_matches_the_same_image_on_the_seeded_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-frame PNG folder gives the image path's scores, boxes and masks."""
    _require_metal()
    model = _tiny_image_model()

    def fake_build_image_model(**_kwargs: object) -> Sam3Image:
        """Provide the small native image model to the runner."""
        return model

    monkeypatch.setattr(medmlx, "_build_image_model", fake_build_image_model)
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as source:
        image = source.convert("RGB").resize((36, 44))
    image.save(tmp_path / "scan.png")
    frames = tmp_path / "frames"
    frames.mkdir()
    image.save(frames / "00000.png")
    prompts: dict[str, object] = {
        "prompt": "lesion",
        "box_cxcywh_normalized": [0.5, 0.5, 0.6, 0.5],
        "confidence_threshold": 0.0,
        "resolution": 336,
    }
    run = cast("Callable[..., medmlx.RunResult]", medmlx.run)
    image_result = run(image_path=str(tmp_path / "scan.png"), output_dir=str(tmp_path / "a"), **prompts)
    video_result = run(video_path=str(frames), output_dir=str(tmp_path / "b"), **prompts)

    def outputs(result: medmlx.RunResult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        details = result["details"]
        return (
            np.load(result["outputs"]["mask"], allow_pickle=False),
            np.asarray(details["boxes_xyxy"], dtype=np.float64).reshape(-1, 4),
            np.asarray(details["scores"], dtype=np.float64),
        )

    image_masks, image_boxes, image_scores = outputs(image_result)
    video_masks, video_boxes, video_scores = outputs(video_result)
    assert image_masks.shape[0] > 0
    np.testing.assert_array_equal(video_scores, image_scores)
    np.testing.assert_allclose(video_boxes, image_boxes, rtol=0, atol=1e-4)
    np.testing.assert_array_equal(video_masks, image_masks)
    assert image_result["details"]["object_ids"] is None
    assert video_result["details"]["object_ids"] == list(range(image_masks.shape[0]))


def test_resident_model_isolates_prompts_and_reloads_replaced_pixels(
    image_path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated cases, a failed case and an in-place replacement match fresh runs."""
    _require_metal()
    model = _tiny_image_model()

    def seeded_model(**_: object) -> Sam3Image:
        return model

    monkeypatch.setattr(medmlx, "_build_image_model", seeded_model)
    with medmlx.load_model() as session:
        first = session.run(
            image_path=image_path, output_dir=tmp_path / "initial", resolution=336,
            prompt="lungs", point_xy_normalized=[0.4, 0.6], confidence_threshold=1.0,
        )
        assert first["details"]["num_detections"] == 0
        with pytest.raises(InvalidInputError):
            session.run(image_path=image_path, output_dir=tmp_path / "initial", prompt="a")
        for index, resolution in enumerate((336, 336, 168)):
            if index == 1:
                chest_frame((30, 40), offset=100).save(image_path)
            box = [0.4, 0.5, 0.7, 0.7]
            with collect_stages() as stages:
                repeated = session.run(
                    image_path=image_path, output_dir=tmp_path / f"warm-{index}",
                    box_cxcywh_normalized=box, resolution=resolution, confidence_threshold=0.0,
                )
            assert set(stages) == {"preprocessing", "inference", "writing"}
            with collect_stages() as stages:
                fresh = medmlx.run(
                    image_path=image_path, output_dir=tmp_path / f"fresh-{index}",
                    box_cxcywh_normalized=box, resolution=resolution, confidence_threshold=0.0,
                )
            assert set(stages) == {"loading", "preprocessing", "inference", "writing"}
            assert repeated["details"] == fresh["details"]
            for role in ("mask", "detections"):
                assert Path(repeated["outputs"][role]).read_bytes() == Path(
                    fresh["outputs"][role]
                ).read_bytes()
    with pytest.raises(RuntimeError, match="closed"):
        session.run(image_path=image_path, output_dir=tmp_path / "closed", prompt="lungs")


def _forbid_model_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if the runner builds a model."""

    def unexpected_build(**_kwargs: object) -> Sam3Image:
        """Reject model construction for inputs that must fail first."""
        raise AssertionError("the model must not be built for invalid input")

    monkeypatch.setattr(medmlx, "_build_image_model", unexpected_build)


def _high_bit_depth_png(path: Path) -> None:
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as source:
        pixels = np.asarray(source.convert("L").resize((4, 5)), dtype=np.uint16) * 257
    Image.fromarray(pixels).save(path)
    with Image.open(path) as image:
        assert image.mode.startswith("I")


@pytest.mark.parametrize(
    "case",
    ["frame-out-of-range", "unreadable-frame", "high-bit-depth-frame", "high-bit-depth-image", "no-images"],
)
def test_bad_inputs_are_input_errors_before_the_model_loads(
    tmp_path: Path, output_dir: str, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Unreadable inputs and bad frame indices never reach model loading."""
    _forbid_model_build(monkeypatch)
    folder = tmp_path / "frames"
    folder.mkdir()
    request: dict[str, object] = {"video_path": str(folder), "prompt": "lesion"}
    if case == "frame-out-of-range":
        with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as source:
            frame = source.convert("RGB").resize((6, 4))
            for index in range(2):
                frame.save(folder / f"{index}.png")
        request["frame_index"] = 2
    elif case == "unreadable-frame":
        (folder / "0.png").write_bytes(b"not a png")
    elif case == "high-bit-depth-frame":
        _high_bit_depth_png(folder / "0.png")
    elif case == "high-bit-depth-image":
        _high_bit_depth_png(tmp_path / "scan.png")
        request = {"image_path": str(tmp_path / "scan.png"), "prompt": "lesion"}
    else:
        (folder / "._0.png").write_bytes(b"macOS sidecar")
    run = cast("Callable[..., object]", medmlx.run)
    with pytest.raises(InvalidInputError):
        run(output_dir=output_dir, **request)
    assert not Path(output_dir).exists()


def test_video_file_without_opencv_is_a_missing_dependency(
    tmp_path: Path, output_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A video file needs the OpenCV extra, reported before the model loads."""
    _forbid_model_build(monkeypatch)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not decoded")
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(MissingDependencyError) as error:
        medmlx.run(video_path=str(clip), output_dir=output_dir, prompt="lesion")
    assert error.value.extra == "video"
    assert not Path(output_dir).exists()


def test_video_frames_take_the_image_prompts(
    tmp_path: Path, output_dir: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A video frame accepts every image prompt combination and is segmented as an image."""
    _stub_image_model(monkeypatch)
    received: list[dict[str, object]] = []

    def fake_segment(**kwargs: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Record the request and return deterministic outputs."""
        received.append(kwargs)
        return _fake_image_outputs()

    monkeypatch.setattr(medmlx, "_segment_image", fake_segment)
    folder = tmp_path / "frames"
    folder.mkdir()
    for index in range(2):
        chest_frame((6, 4), marker=index).save(folder / f"{index:04d}.tif")
    (folder / "._0000.tif").write_bytes(b"macOS sidecar")
    result = medmlx.run(
        video_path=str(folder),
        output_dir=output_dir,
        prompt="lesion",
        box_cxcywh_normalized=[0.9, 0.5, 0.4, 0.2],  # extends past the right edge, as images allow
        point_xy_normalized=[0.2, 0.3],
        frame_index=1,
    )
    (request,) = received
    frame = request["image"]
    assert isinstance(frame, Image.Image)
    assert frame.size == (6, 4) and frame.getpixel((0, 0)) == (1, 0, 0)
    assert result["details"]["prompt"] == "lesion"
    assert result["details"]["box_cxcywh_normalized"] == [0.9, 0.5, 0.4, 0.2]
    assert result["details"]["point_xy_normalized"] == [0.2, 0.3]
    assert result["details"]["object_ids"] == [0, 1]
    assert result["details"]["boxes_xyxy"] == [[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 5.0, 3.0]]
