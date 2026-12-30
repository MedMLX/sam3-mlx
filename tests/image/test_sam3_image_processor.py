"""Image preprocessing, prompt state and synthetic grounding output contracts."""

import importlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TypedDict, cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image, UnidentifiedImageError

import sam3_mlx.model.sam3_image_processor as image_processor
from sam3_mlx.mlx_runtime import to_numpy
from sam3_mlx.model.box_ops import box_cxcywh_to_xyxy
from sam3_mlx.model.data_misc import FindStage
from sam3_mlx.model.geometry_encoders import Prompt
from sam3_mlx.model.sam3_image import RawPrediction
from sam3_mlx.model.sam3_image_processor import (
    ImageSource,
    ProcessorState,
    Sam3Processor,
    _resize_uint8_bilinear_mx,  # pyright: ignore[reportPrivateUsage]
    normalize_text_prompt_key,
    transform,
)
from tests._images import chest_input
from tests._json_contracts import require_list, require_mapping
from tests._paths import MEDICAL_FIXTURE_ROOT
from tests._resize_reference import resize_reference_float32


class _GroundingCall(TypedDict):
    backbone_out: Mapping[str, object]
    find_input: FindStage
    geometric_prompt: Prompt


class _FakeBackbone:
    def __init__(self) -> None:
        self.forward_image_inputs: list[mx.array] = []
        self.forward_text_calls: list[list[str]] = []

    def forward_image(self, image: mx.array) -> Mapping[str, object]:
        self.forward_image_inputs.append(image)
        return {"image_batch": image}

    def forward_text(
        self,
        prompts: list[str],
    ) -> dict[str, mx.array]:
        self.forward_text_calls.append(prompts)
        return {
            "language_features": mx.zeros((1, len(prompts), 1), dtype=mx.float32),
            "language_mask": mx.zeros((len(prompts), 1), dtype=mx.bool_),
        }


class FakeModel:
    precision: str
    training: bool

    def __init__(self, outputs: RawPrediction | None = None) -> None:
        self.backbone = _FakeBackbone()
        self.precision = "fp32"
        self.training = False
        self.inst_interactive_predictor = None
        self.outputs = outputs
        self.predict_raw_calls: list[_GroundingCall] = []

    def predict_raw(
        self,
        backbone_out: Mapping[str, object],
        find_input: FindStage,
        geometric_prompt: Prompt,
    ) -> RawPrediction:
        self.predict_raw_calls.append(
            {
                "backbone_out": backbone_out,
                "find_input": find_input,
                "geometric_prompt": geometric_prompt,
            }
        )
        if self.outputs is None:
            raise RuntimeError("scripted grounding outputs were not configured")
        return self.outputs


def _logit(probabilities: object) -> npt.NDArray[np.float32]:
    probabilities = to_numpy(probabilities, dtype=np.float32)
    return np.log(probabilities / (1.0 - probabilities)).astype(np.float32)


def _raw(
    *,
    logits: mx.array,
    boxes: mx.array,
    masks: mx.array,
    presence: mx.array,
) -> RawPrediction:
    return {
        "pred_logits": logits,
        "pred_boxes": boxes,
        "pred_boxes_xyxy": box_cxcywh_to_xyxy(boxes),
        "pred_masks": masks,
        "presence_logit_dec": presence,
        "semantic_seg": mx.zeros((masks.shape[0], 1, *masks.shape[2:])),
    }


def _state_mapping(state: ProcessorState, key: str) -> Mapping[str, object]:
    return require_mapping(state.get(key), f"processor state {key}")


def _mapping_array(mapping: Mapping[str, object], key: str) -> mx.array:
    value = mapping.get(key)
    if not isinstance(value, mx.array):
        raise TypeError(f"{key} must be an MLX array")
    return value


def _state_array(state: ProcessorState, key: str) -> mx.array:
    value = state.get(key)
    if not isinstance(value, mx.array):
        raise TypeError(f"processor state {key} must be an MLX array")
    return value


def _state_array_list(state: ProcessorState, key: str) -> list[mx.array]:
    arrays: list[mx.array] = []
    for item in require_list(state.get(key), f"processor state {key}"):
        if not isinstance(item, mx.array):
            raise TypeError(f"processor state {key} must contain MLX arrays")
        arrays.append(item)
    return arrays


def _prompted_state(processor: Sam3Processor, size: tuple[int, int]) -> ProcessorState:
    state = processor.set_image(_real_rgb_image(*size))
    return processor.set_text_prompt("shoe", state, run_grounding=False)


def test_predict_uses_strict_threshold_and_keeps_detection_order() -> None:
    """A score equal to the cutoff is excluded; passing detections keep query order."""
    model = FakeModel(
        _raw(
            logits=mx.array(
                [[[0.0], [float(_logit(0.5001))], [float(_logit(0.8))], [float(_logit(0.49))]]],
                dtype=mx.float32,
            ),
            boxes=mx.full((1, 4, 4), 0.5),
            masks=mx.full((1, 4, 1, 1), 4.0),
            # sigmoid(30) is exactly 1.0 in FP32, so scores equal the query probabilities.
            presence=mx.array([[30.0]], dtype=mx.float32),
        )
    )
    processor = Sam3Processor(model, resolution=14, confidence_threshold=0.5)

    state = processor.predict(_prompted_state(processor, (4, 2)))

    np.testing.assert_allclose(
        to_numpy(_state_array(state, "scores")), [0.5001, 0.8], rtol=0.0, atol=1e-6
    )
    assert _state_array(state, "boxes").shape == (2, 4)
    assert _state_array(state, "masks").shape == (2, 1, 2, 4)

    empty = Sam3Processor(model, resolution=14, confidence_threshold=0.9)
    empty_state = empty.predict(_prompted_state(empty, (4, 2)))
    assert _state_array(empty_state, "scores").shape == (0,)
    assert _state_array(empty_state, "boxes").shape == (0, 4)
    assert _state_array(empty_state, "masks").shape == (0, 1, 2, 4)


def test_bf16_scores_round_probabilities_before_thresholding() -> None:
    """A weak BF16 probability rounded to the cutoff does not pass the strict test."""
    model = FakeModel(
        _raw(
            logits=mx.array([[[0.003], [4.0]]], dtype=mx.bfloat16),
            presence=mx.array([[10.0]], dtype=mx.bfloat16),
            boxes=mx.full((1, 2, 4), 0.5),
            masks=mx.array([[[[0.003]], [[4.0]]]], dtype=mx.bfloat16),
        )
    )
    processor = Sam3Processor(model, resolution=14, confidence_threshold=0.5)

    state = processor.predict(_prompted_state(processor, (4, 4)))

    # CUDA's BF16 sigmoid rounds the weak positive to exactly 0.5.
    np.testing.assert_array_equal(to_numpy(_state_array(state, "scores")), [0.98046875])


@pytest.mark.parametrize(
    ("name", "value"),
    [("resolution", 15), ("resolution", True), ("text_cache_size", -1),
     ("mask_batch_bytes", 0), ("mask_batch_bytes", True)],
)
def test_processor_rejects_invalid_configuration(name: str, value: object) -> None:
    arguments: dict[str, object] = {"resolution": 14, name: value}
    construct = cast(Callable[..., Sam3Processor], Sam3Processor)
    with pytest.raises(ValueError):
        construct(FakeModel(), **arguments)
    with pytest.raises(ValueError):
        transform(_real_rgb_image(4, 2), resolution=13)


def _xray_pixels() -> npt.NDArray[np.uint8]:
    """Read the sourced chest X-ray used by the resize reference cases."""
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _resize_uint8(
    image: npt.NDArray[np.uint8], size: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    """Resize on Metal as ``transform`` does and return host pixels."""
    return to_numpy(_resize_uint8_bilinear_mx(mx.array(image), size), dtype=np.uint8)


def test_resize_uint8_bilinear_matches_torchvision_upsample_literal() -> None:
    image = _xray_pixels()[400:402, 300:302]
    expected = np.array([[162, 163, 165, 166], [162, 162, 164, 166],
                         [160, 162, 164, 164], [160, 161, 163, 164]], dtype=np.uint8)
    np.testing.assert_array_equal(
        _resize_uint8(image, (4, 4)),
        np.repeat(expected[..., None], 3, axis=2),
    )


def test_resize_uint8_bilinear_matches_torchvision_float_tie_direction() -> None:
    # This real X-ray row has 174 and 183 at columns 21 and 22.
    image = _xray_pixels()[526:527, 16:272]
    resized = _resize_uint8(image, (4, 1008))
    assert resized[0, 87, 2] == 181


def test_resize_uint8_bilinear_matches_torchvision_antialiased_downsample_literal() -> None:
    image = _xray_pixels()[400:405, 300:304]
    expected = np.array([[162, 166, 169], [161, 164, 168]], dtype=np.uint8)
    np.testing.assert_array_equal(
        _resize_uint8(image, (2, 3)),
        np.repeat(expected[..., None], 3, axis=2),
    )


def _real_rgb_image(width: int, height: int) -> Image.Image:
    """Resize the sourced chest X-ray to the test's requested dimensions."""
    with Image.open(MEDICAL_FIXTURE_ROOT / "chest_xray.jpg") as image:
        return image.convert("RGB").resize((width, height))


class _PathLikeStr:
    def __init__(self, path: Path) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return str(self._path)


def _attribute(value: object, name: str) -> object:
    return getattr(value, name)


def _require_callable(value: object, context: str) -> Callable[..., object]:
    if not callable(value):
        raise TypeError(f"{context} must be callable")
    return value


def _callable_attribute(value: object, name: str) -> Callable[..., object]:
    return _require_callable(_attribute(value, name), name)


def _call_method(value: object, name: str, *args: object) -> object:
    return _callable_attribute(value, name)(*args)


def test_transform_matches_torchvision_on_real_image_aspect_ratios() -> None:
    torch_module = importlib.import_module("torch")
    v2_module = importlib.import_module("torchvision.transforms.v2")
    functional_module = importlib.import_module("torchvision.transforms.v2.functional")

    compose = _callable_attribute(v2_module, "Compose")
    to_dtype = _callable_attribute(v2_module, "ToDtype")
    normalize = _callable_attribute(v2_module, "Normalize")
    to_image = _callable_attribute(functional_module, "to_image")

    resolution = 42
    official_transform = _require_callable(
        compose(
            [
                to_dtype(_attribute(torch_module, "uint8"), scale=True),
                to_dtype(_attribute(torch_module, "float32"), scale=True),
                normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        ),
        "torchvision Compose result",
    )

    for image in (
        _real_rgb_image(resolution, resolution),
        _real_rgb_image(7, 5),
        _real_rgb_image(64, 21),
        _real_rgb_image(21, 64),
        _real_rgb_image(73, 119),
    ):
        official_tensor = resize_reference_float32(to_image(image), (resolution, resolution))
        official_hwc = _call_method(official_tensor, "permute", 1, 2, 0)
        official_uint8 = to_numpy(
            _call_method(official_hwc, "numpy"),
            dtype=np.uint8,
        )
        local_uint8 = _resize_uint8(
            to_numpy(image, dtype=np.uint8),
            (resolution, resolution),
        )
        np.testing.assert_array_equal(local_uint8, official_uint8)

        transformed_tensor = official_transform(official_tensor)
        official = to_numpy(
            _call_method(transformed_tensor, "numpy"),
            dtype=np.float32,
        )
        local_tensor = transform(image, resolution=resolution)
        local = to_numpy(local_tensor)

        np.testing.assert_allclose(local, official, rtol=0.0, atol=1e-6)
        official_bf16 = _call_method(
            transformed_tensor, "to", _attribute(torch_module, "bfloat16")
        )
        np.testing.assert_array_equal(
            to_numpy(local_tensor.astype(mx.bfloat16).astype(mx.float32)),
            to_numpy(_call_method(_call_method(official_bf16, "float"), "numpy")),
        )


def test_set_image_paths_pil_and_numpy_encode_identically(tmp_path: Path) -> None:
    image = _real_rgb_image(4, 2)
    path = tmp_path / "image.png"
    image.save(path)
    model = FakeModel()
    processor = Sam3Processor(model, resolution=14)
    sources: list[ImageSource] = [
        image,
        str(path),
        path,
        cast(ImageSource, _PathLikeStr(path)),
        to_numpy(image, dtype=np.uint8),
    ]

    states = [processor.set_image(source) for source in sources]

    encoded = [to_numpy(item) for item in model.backbone.forward_image_inputs]
    assert encoded[0].shape == (1, 3, 14, 14)
    for value in encoded[1:]:
        np.testing.assert_array_equal(value, encoded[0])
    assert {(state["original_height"], state["original_width"]) for state in states} == {
        (2, 4)
    }


@pytest.mark.parametrize(
    "kind", ["pil-i16", "pil-i32", "pil-float", "uint16-array", "negative-array", "float-array"]
)
def test_high_bit_depth_images_are_rejected_instead_of_clipped(kind: str) -> None:
    pixels = _xray_pixels()[400:402, 300:303, 0]
    high = pixels.astype(np.uint16) * 257
    inputs: dict[str, ImageSource] = {
        "pil-i16": Image.fromarray(high),
        "pil-i32": Image.fromarray(high.astype(np.int32)),
        "pil-float": Image.fromarray(pixels.astype(np.float32)),
        "uint16-array": high,
        "negative-array": -pixels.astype(np.int16),
        "float-array": pixels.astype(np.float32) * 2,
    }
    processor = Sam3Processor(FakeModel(), resolution=14)
    with pytest.raises(ValueError, match="8-bit"):
        processor.set_image(inputs[kind])
    with pytest.raises(ValueError, match="8-bit"):
        transform(inputs[kind], resolution=14)


def test_sixteen_bit_png_path_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ct16.png"
    pixels = _xray_pixels()[400:402, 300:303, 0].astype(np.uint16) * 257
    Image.fromarray(pixels).save(path)
    with Image.open(path) as opened:
        assert opened.mode.startswith("I")

    with pytest.raises(ValueError, match="8-bit"):
        Sam3Processor(FakeModel(), resolution=14).set_image(path)


@pytest.mark.parametrize("suffix", [".png", ".tiff"])
@pytest.mark.parametrize("channels", [3, 4])
def test_multichannel_depth_is_checked_before_decode(
    tmp_path: Path, suffix: str, channels: int,
) -> None:
    """Pillow exposes both 8- and 16-bit color sources as RGB or RGBA."""
    cv2 = pytest.importorskip("cv2")
    pixels = np.repeat(_xray_pixels()[400:402, 300:303, :1], channels, axis=2)
    path = tmp_path / ("frame" + suffix)
    processor = Sam3Processor(FakeModel(), resolution=14)
    assert cv2.imwrite(str(path), pixels)
    assert processor.set_image(path)["original_width"] == 3

    assert cv2.imwrite(str(path), pixels.astype(np.uint16) * 257)
    with Image.open(path) as opened:
        assert opened.mode in ("RGB", "RGBA")
        with pytest.raises(ValueError, match="8-bit"):
            processor.set_image(opened)
    with pytest.raises(ValueError, match="8-bit"):
        transform(path, resolution=14)


def test_eight_bit_values_in_wider_dtypes_and_unit_floats_are_accepted() -> None:
    pixels = _xray_pixels()[400:402, 300:303, 0]
    expected = to_numpy(transform(pixels, resolution=14))
    for wider in (pixels.astype(np.uint16), pixels.astype(np.int32), pixels.astype(np.float32)):
        np.testing.assert_array_equal(to_numpy(transform(wider, resolution=14)), expected)


def test_unit_float_arrays_convert_to_uint8_as_torchvision_does() -> None:
    """Float [0, 1] pixels take upstream's v2.ToDtype(torch.uint8, scale=True) levels."""
    torch_module = importlib.import_module("torch")
    v2_module = importlib.import_module("torchvision.transforms.v2")
    to_dtype = _callable_attribute(v2_module, "ToDtype")
    to_image = _callable_attribute(_attribute(v2_module, "functional"), "to_image")
    official = _require_callable(
        to_dtype(_attribute(torch_module, "uint8"), scale=True), "ToDtype"
    )
    for dtype in (np.float32, np.float64):
        unit = _xray_pixels()[400:409, 300:311].astype(dtype) / 255
        expected = to_numpy(
            _call_method(_call_method(official(to_image(unit)), "permute", 1, 2, 0), "numpy"),
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(
            to_numpy(transform(unit, resolution=14)),
            to_numpy(transform(expected, resolution=14)),
        )


def test_set_image_rejects_missing_path_invalid_file_and_invalid_type(
    tmp_path: Path,
) -> None:
    processor = Sam3Processor(FakeModel(), resolution=14)
    not_image = tmp_path / "not_image.txt"
    not_image.write_text("not an image", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        processor.set_image(tmp_path / "missing.jpg")
    with pytest.raises(UnidentifiedImageError):
        processor.set_image(str(not_image))
    with pytest.raises(ValueError):
        processor.set_image(cast(ImageSource, object()))


def test_set_image_batch_accepts_mixed_sources_and_records_each_size(
    tmp_path: Path,
) -> None:
    image = _real_rgb_image(4, 2)
    path = tmp_path / "image.png"
    image.save(path)
    model = FakeModel()
    processor = Sam3Processor(model, resolution=14)

    state = processor.set_image_batch(
        [str(path), image, np.asarray(_real_rgb_image(5, 3), dtype=np.uint8)]
    )

    assert state["original_heights"] == [2, 2, 3]
    assert state["original_widths"] == [4, 4, 5]
    batch = to_numpy(model.backbone.forward_image_inputs[-1], dtype=np.float32)
    assert batch.shape == (3, 3, 14, 14)
    np.testing.assert_array_equal(batch[0], batch[1])


def test_set_image_batch_rejects_bare_path_string(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    _real_rgb_image(4, 2).save(path)
    processor = Sam3Processor(FakeModel(), resolution=14)
    state = processor.set_image(_real_rgb_image(4, 2))
    processor.set_text_prompt("shoe", state, run_grounding=False)

    with pytest.raises(ValueError):
        processor.set_image_batch(str(path), state=state)
    with pytest.raises(ValueError):
        processor.set_image_batch([], state=state)

    assert (state["original_height"], state["original_width"]) == (2, 4)
    assert "geometric_prompt" in state
    assert "language_features" in _state_mapping(state, "backbone_out")


@pytest.mark.parametrize(
    ("kind", "coordinates", "label", "exception"),
    [
        ("box", [0.5, 0.5, float("nan"), 0.2], True, ValueError),
        ("box", [0.5, 0.5, 1.1, 0.2], True, ValueError),
        ("box", [0.5, 0.5, 0.0, 0.2], True, ValueError),
        ("point", [1 + 1e-10, 0.5], True, ValueError),
        ("point", ["0.4", "0.5"], True, ValueError),
        ("point", [False, True], True, ValueError),
        ("point", [0.5, 0.5], 1, TypeError),
    ],
)
def test_single_prompts_reject_invalid_inputs_without_mutating_state(
    kind: str, coordinates: list[float], label: object, exception: type[Exception]
) -> None:
    """Single prompts enforce the batch contract before creating text or geometry state."""
    model = FakeModel()
    processor = Sam3Processor(model, resolution=14)
    state = processor.set_image(_real_rgb_image(4, 2))
    backbone = _state_mapping(state, "backbone_out")
    action = processor.add_geometric_prompt if kind == "box" else processor.add_point_prompt

    with pytest.raises(exception):
        action(coordinates, cast(bool, label), state, run_grounding=False)

    assert _state_mapping(state, "backbone_out") is backbone
    assert "geometric_prompt" not in state
    assert "language_features" not in backbone
    assert model.backbone.forward_text_calls == []


@pytest.mark.parametrize("cache_size", [0, 2])
def test_prompt_replacement_is_atomic_and_deferred_edits_invalidate_old_masks(
    cache_size: int,
) -> None:
    """A failed prompt keeps the previous prediction and a pending prompt has none yet."""
    model = FakeModel(_three_query_outputs(10.0))
    processor = Sam3Processor(model, resolution=14, text_cache_size=cache_size)
    state = processor.set_image(_real_rgb_image(8, 4))
    processor.set_text_prompt("  shoe\t red  ", state)
    assert model.backbone.forward_text_calls[-1] == ["shoe red"]
    processor.add_point_prompt([0.5, 0.5], True, state)
    before = to_numpy(state["masks"]).copy()
    language = _language_outputs(state)
    with pytest.raises(ValueError, match=r"text|prompt"):
        processor.set_text_prompt("  ", state)
    model.outputs = _three_query_outputs(float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        processor.set_text_prompt("another object", state)
    with pytest.raises(ValueError, match="non-finite"):
        processor.add_point_prompt([0.25, 0.15], False, state)
    assert _language_outputs(state)["language_features"] is language["language_features"]
    np.testing.assert_array_equal(to_numpy(state["masks"]), before)
    prompt = state["geometric_prompt"]
    assert isinstance(prompt, Prompt) and prompt.point_embeddings.shape[0] == 1

    processor.add_point_prompt([0.4, 0.3], False, state, run_grounding=False)
    assert {"boxes", "scores", "masks", "semantic_seg"}.isdisjoint(state)
    model.outputs = _three_query_outputs(10.0)
    assert processor.predict(state) is state
    processor.set_text_prompt("shoe", state, run_grounding=False)
    assert {"boxes", "scores", "masks", "semantic_seg"}.isdisjoint(state)
    assert processor.predict(state) is state
    prompt = state["geometric_prompt"]
    assert isinstance(prompt, Prompt)
    np.testing.assert_array_equal(to_numpy(prompt.point_labels), [[True], [False]])


@pytest.mark.parametrize("value", [True, float("nan"), -0.1, 1.1])
def test_invalid_threshold_cannot_change_an_existing_processor(value: float) -> None:
    processor = Sam3Processor(FakeModel(_three_query_outputs(10.0)), resolution=14)
    with pytest.raises(ValueError, match="threshold"):
        processor.confidence_threshold = value
    assert processor.confidence_threshold == 0.5
    assert _state_array(processor.predict(_prompted_state(processor, (8, 4))), "scores").size == 2


def test_batch_text_prompt_returns_per_image_outputs_with_sizes_and_thresholding() -> (
    None
):
    presence_logit = 10.0
    outputs = _raw(
        boxes=mx.array(
            [
                [
                    [0.5, 0.5, 0.2, 0.2],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.1, 0.1, 0.2, 0.2],
                ],
                [
                    [0.5, 0.5, 1.0, 0.5],
                    [0.5, 0.5, 0.2, 0.2],
                    [0.25, 0.25, 0.5, 0.5],
                ],
            ],
            dtype=mx.float32,
        ),
        logits=mx.array(
            _logit(
                [
                    [[0.2], [0.8], [0.5]],
                    [[0.7], [0.49], [0.95]],
                ]
            ),
            dtype=mx.float32,
        ),
        masks=mx.array(
            [
                [[[-4.0]], [[2.0]], [[4.0]]],
                [[[2.0]], [[2.0]], [[-4.0]]],
            ],
            dtype=mx.float32,
        ),
        presence=mx.array(
            [[presence_logit], [presence_logit]],
            dtype=mx.float32,
        ),
    )
    model = FakeModel(outputs=outputs)
    processor = Sam3Processor(model, resolution=14, confidence_threshold=0.5)
    state = processor.set_image_batch(
        [
            _real_rgb_image(4, 2),
            _real_rgb_image(2, 4),
        ]
    )

    result = processor.set_text_prompt("truck", state)

    call = model.predict_raw_calls[-1]
    find_input = call["find_input"]
    np.testing.assert_array_equal(to_numpy(find_input.img_ids), np.array([0, 1]))
    np.testing.assert_array_equal(to_numpy(find_input.text_ids), np.array([0, 0]))
    assert model.backbone.forward_text_calls == [["truck"]]
    box_embeddings = call["geometric_prompt"].box_embeddings
    assert box_embeddings is not None and box_embeddings.shape == (0, 2, 4)

    boxes = _state_array_list(result, "boxes")
    scores = _state_array_list(result, "scores")
    masks = _state_array_list(result, "masks")
    assert len(boxes) == 2
    assert len(scores) == 2
    assert masks[0].shape == (1, 1, 2, 4)
    assert masks[1].shape == (2, 1, 4, 2)
    assert "masks_logits" not in result

    np.testing.assert_allclose(
        to_numpy(boxes[0]),
        np.array([[1.0, 0.5, 3.0, 1.5]], dtype=np.float32),
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        to_numpy(boxes[1]),
        np.array(
            [
                [0.0, 1.0, 2.0, 3.0],
                [0.0, 0.0, 1.0, 2.0],
            ],
            dtype=np.float32,
        ),
        rtol=0.0,
        atol=1e-6,
    )
    presence = 1.0 / (1.0 + np.exp(-presence_logit))
    np.testing.assert_allclose(
        to_numpy(scores[0]),
        np.array([0.8 * presence], dtype=np.float32),
        rtol=0.0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(scores[1]),
        np.array([0.7 * presence, 0.95 * presence], dtype=np.float32),
        rtol=0.0,
        atol=1e-5,
    )
    assert to_numpy(masks[0]).all()
    assert to_numpy(masks[1][0]).all()
    assert not to_numpy(masks[1][1]).any()


@pytest.mark.parametrize("kind", ["box", "point"])
def test_batch_geometry_broadcasts_prompt_and_preserves_negative_labels(
    kind: str,
) -> None:
    """Broadcast one box or point across the batch without changing negative labels."""
    model = FakeModel()
    processor = Sam3Processor(model)
    state: ProcessorState = {
        "backbone_out": {"image_batch": mx.array(np.repeat(chest_input((4, 4)), 2, axis=0))},
        "original_heights": [2, 4],
        "original_widths": [4, 2],
    }
    coordinates = [0.5, 0.5, 0.25, 0.25] if kind == "box" else [0.3, 0.7]
    action = (
        processor.add_geometric_prompt if kind == "box" else processor.add_point_prompt
    )
    action(coordinates, False, state, run_grounding=False)
    prompt = state["geometric_prompt"]
    assert isinstance(prompt, Prompt)
    embeddings = prompt.box_embeddings if kind == "box" else prompt.point_embeddings
    labels = prompt.box_labels if kind == "box" else prompt.point_labels
    assert embeddings is not None
    assert labels is not None
    np.testing.assert_allclose(to_numpy(embeddings), [[coordinates, coordinates]])
    np.testing.assert_array_equal(to_numpy(labels), [[False, False]])


def test_point_sets_match_successive_edits_for_every_image() -> None:
    """A mixed click set keeps order, signs and any existing point for every image."""
    processor = Sam3Processor(FakeModel(), resolution=14)
    images = [_real_rgb_image(4, 3), _real_rgb_image(2, 5)]
    state = processor.set_image_batch(images)
    processor.add_point_prompt([0.1, 0.2], True, state, run_grounding=False)
    original = state["geometric_prompt"]
    clicks = [[0.5, 0.6], [0.3, 0.4]]
    with pytest.raises(ValueError, match="label"):
        processor.add_point_prompt(clicks, [True], state, run_grounding=False)
    assert state["geometric_prompt"] is original
    processor.add_point_prompt(clicks, [False, True], state, run_grounding=False)
    processor.add_point_prompt(clicks, False, state, run_grounding=False)
    prompt = cast(Prompt, state["geometric_prompt"])
    expected = np.array([[0.1, 0.2], *clicks, *clicks], dtype=np.float32)
    np.testing.assert_array_equal(to_numpy(prompt.point_embeddings), np.stack([expected]*2, axis=1))
    np.testing.assert_array_equal(
        to_numpy(prompt.point_labels), [[True]*2, [False]*2, [True]*2, [False]*2, [False]*2],
    )
    assert not to_numpy(prompt.point_mask).any()


def test_failed_set_image_preserves_previous_image_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An encoder failure preserves prior features, prompts, masks and caller state."""
    model = FakeModel(
        _raw(
            boxes=mx.array([[[0.5, 0.5, 1.0, 1.0]]], dtype=mx.float32),
            logits=mx.full((1, 1, 1), 10.0, dtype=mx.float32),
            masks=mx.full((1, 1, 1, 1), 10.0, dtype=mx.float32),
            presence=mx.full((1, 1), 10.0, dtype=mx.float32),
        )
    )
    processor = Sam3Processor(model, resolution=14)
    state = processor.set_image(_real_rgb_image(4, 2))
    processor.set_text_prompt("shoe", state)
    original_image = model.backbone.forward_image_inputs[-1]
    original_forward = model.backbone.forward_image
    original_masks = to_numpy(state["masks"]).copy()
    custom_value = object()
    state["custom"] = custom_value

    def fail_forward_image(image: mx.array) -> Mapping[str, object]:
        raise RuntimeError("scripted encoder failure")

    monkeypatch.setattr(model.backbone, "forward_image", fail_forward_image)
    with pytest.raises(RuntimeError, match="scripted encoder failure"):
        processor.set_image(_real_rgb_image(6, 8), state=state)

    assert _state_mapping(state, "backbone_out")["image_batch"] is original_image
    assert (state["original_height"], state["original_width"]) == (2, 4)
    assert "geometric_prompt" in state
    np.testing.assert_array_equal(to_numpy(state["masks"]), original_masks)
    assert state["custom"] is custom_value
    assert processor.set_text_prompt("shoe", state) is state
    assert to_numpy(state["masks"]).shape == (1, 1, 2, 4)

    monkeypatch.setattr(model.backbone, "forward_image", original_forward)
    assert processor.set_image(_real_rgb_image(6, 8), state) is state
    assert (state["original_height"], state["original_width"]) == (8, 6)
    assert "geometric_prompt" not in state
    assert "masks" not in state
    assert state["custom"] is custom_value
    assert processor.set_text_prompt("shoe", state) is state
    assert to_numpy(state["masks"]).shape == (1, 1, 8, 6)


def test_set_image_after_batch_clears_batch_metadata() -> None:
    model = FakeModel()
    processor = Sam3Processor(model, resolution=14)
    state = processor.set_image_batch(
        [
            _real_rgb_image(4, 2),
            _real_rgb_image(2, 4),
        ]
    )
    state["geometric_prompt"] = {"stale": True}
    state["boxes"] = mx.zeros((1, 4), dtype=mx.float32)
    state["scores"] = mx.zeros((1,), dtype=mx.float32)

    state = processor.set_image(_real_rgb_image(6, 8), state)

    assert "original_heights" not in state
    assert "original_widths" not in state
    assert state["original_height"] == 8
    assert state["original_width"] == 6
    assert "geometric_prompt" not in state
    assert "boxes" not in state
    assert "scores" not in state
    assert _mapping_array(
        _state_mapping(state, "backbone_out"), "image_batch"
    ).shape == (
        1,
        3,
        14,
        14,
    )


class _UniqueTextBackbone(_FakeBackbone):
    def forward_text(
        self,
        prompts: list[str],
    ) -> dict[str, mx.array]:
        self.forward_text_calls.append(prompts)
        seed = float(sum(ord(char) for char in prompts[0]))
        return {
            "language_features": mx.full((1, len(prompts), 1), seed, dtype=mx.float32),
            "language_mask": mx.zeros((len(prompts), 1), dtype=mx.bool_),
        }


class _UniqueTextModel(FakeModel):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _UniqueTextBackbone()


def _language_outputs(state: ProcessorState) -> dict[str, mx.array]:
    backbone_out = _state_mapping(state, "backbone_out")
    return {
        key: _mapping_array(backbone_out, key)
        for key in ("language_features", "language_mask")
    }


def test_normalize_text_prompt_key_is_exact_after_whitespace() -> None:
    """Collapse whitespace for cache identity without folding letter case."""
    assert normalize_text_prompt_key("  shoe\t red  ") == "shoe red"
    assert normalize_text_prompt_key("Shoe") == "Shoe"


def test_text_cache_hits_misses_and_equals_uncached_outputs() -> None:
    """Share cached text tensors across states while keeping their backbone mappings separate."""
    cached_model = _UniqueTextModel()
    uncached_model = _UniqueTextModel()
    cached = Sam3Processor(cached_model, resolution=14, text_cache_size=4)
    uncached = Sam3Processor(uncached_model, resolution=14, text_cache_size=0)
    image = _real_rgb_image(4, 4)

    cached_state = cached.set_image(image)
    uncached_state = uncached.set_image(image)
    first = cached.set_text_prompt("shoe", cached_state, run_grounding=False)
    second = cached.set_text_prompt(
        "  shoe  ", cached.set_image(image), run_grounding=False
    )
    expected = uncached.set_text_prompt("shoe", uncached_state, run_grounding=False)

    assert cached_model.backbone.forward_text_calls == [["shoe"]]
    assert uncached_model.backbone.forward_text_calls == [["shoe"]]
    first_outputs = _language_outputs(first)
    second_outputs = _language_outputs(second)
    expected_outputs = _language_outputs(expected)
    assert first_outputs.keys() == expected_outputs.keys() == second_outputs.keys()
    for key in first_outputs:
        np.testing.assert_array_equal(
            to_numpy(first_outputs[key]),
            to_numpy(expected_outputs[key]),
        )
        np.testing.assert_array_equal(
            to_numpy(second_outputs[key]),
            to_numpy(expected_outputs[key]),
        )
        assert first_outputs[key] is second_outputs[key]
    assert first["backbone_out"] is not second["backbone_out"]


def test_text_cache_evicts_least_recent_prompt() -> None:
    """Re-encode a prompt after it is evicted from a two-entry cache."""
    model = _UniqueTextModel()
    processor = Sam3Processor(model, resolution=14, text_cache_size=2)
    image = _real_rgb_image(4, 4)
    state = processor.set_image(image)
    for prompt in ("one", "two", "three"):
        processor.set_text_prompt(prompt, state, run_grounding=False)
    processor.set_text_prompt("one", state, run_grounding=False)

    encoded_prompts = [call[0] for call in model.backbone.forward_text_calls]
    assert encoded_prompts == ["one", "two", "three", "one"]


def test_text_cache_reuses_prompts_and_can_be_disabled() -> None:
    model = _UniqueTextModel()
    processor = Sam3Processor(model, resolution=14, text_cache_size=2)
    image = _real_rgb_image(4, 4)
    state = processor.set_image(image)
    processor.set_text_prompt("shoe", state, run_grounding=False)
    processor.set_text_prompt("shoe", state, run_grounding=False)
    processor.set_text_prompt("truck", state, run_grounding=False)
    processor.set_text_prompt("truck", state, run_grounding=False)
    assert [call[0] for call in model.backbone.forward_text_calls] == ["shoe", "truck"]

    disabled_model = _UniqueTextModel()
    disabled = Sam3Processor(disabled_model, resolution=14, text_cache_size=0)
    disabled_state = disabled.set_image(image)
    disabled.set_text_prompt("shoe", disabled_state, run_grounding=False)
    disabled.set_text_prompt("shoe", disabled_state, run_grounding=False)
    assert len(disabled_model.backbone.forward_text_calls) == 2


def _three_query_outputs(presence_logit: float) -> RawPrediction:
    return _raw(
        logits=mx.array(_logit([[[0.2], [0.8], [0.9]]]), dtype=mx.float32),
        boxes=mx.array(
            [[[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.5, 0.5]]],
            dtype=mx.float32,
        ),
        masks=mx.array([[[[-4.0]], [[2.0]], [[4.0]]]], dtype=mx.float32),
        presence=mx.array([[presence_logit]], dtype=mx.float32),
    )


@pytest.mark.parametrize(
    "field",
    ["pred_logits", "presence_logit_dec", "pred_boxes", "pred_masks", "semantic_seg"],
)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_predict_rejects_nonfinite_outputs_before_thresholding(
    field: str, value: float
) -> None:
    """A single non-finite value must not become empty detections or Boolean masks."""
    outputs = _three_query_outputs(10.0)
    arrays = cast(dict[str, mx.array], outputs)
    target = to_numpy(arrays[field], dtype=np.float32)
    flat = target.reshape(-1).copy()
    flat[-1] = value
    arrays[field] = mx.array(flat.reshape(target.shape), dtype=mx.float32)
    processor = Sam3Processor(FakeModel(outputs), resolution=14)
    state = _prompted_state(processor, (8, 4))

    with pytest.raises(ValueError, match="non-finite"):
        processor.predict(state)


def test_processor_predict_raw_is_unfiltered_and_predict_materializes() -> None:
    """Return raw logits before filtering; ``predict`` produces masks, boxes and scores."""
    presence_logit = 10.0
    model = FakeModel(_three_query_outputs(presence_logit))
    processor = Sam3Processor(model, resolution=14, confidence_threshold=0.5)
    state = _prompted_state(processor, (8, 4))

    raw = processor.predict_raw(state)

    assert len(model.predict_raw_calls) == 1
    assert "boxes" not in state
    assert "masks" not in state
    assert raw["pred_logits"].shape == (1, 3, 1)
    assert raw["pred_masks"].shape == (1, 3, 1, 1)

    result = processor.predict(state)
    presence = 1.0 / (1.0 + np.exp(-presence_logit))
    np.testing.assert_allclose(
        to_numpy(_state_array(result, "scores")),
        np.array([0.8 * presence, 0.9 * presence], dtype=np.float32),
        rtol=0.0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        to_numpy(_state_array(result, "boxes")),
        np.array([[3.2, 1.6, 4.8, 2.4], [0.0, 0.0, 4.0, 2.0]], dtype=np.float32),
        rtol=0.0,
        atol=1e-5,
    )
    masks = to_numpy(_state_array(result, "masks"))
    assert masks.shape == (2, 1, 4, 8)
    assert masks.all()
    assert "masks_logits" not in result
    assert len(model.predict_raw_calls) == 2


@pytest.mark.parametrize("batch", [False, True])
def test_reset_prompts_keeps_image_encoding_and_isolates_prompt_state(batch: bool) -> None:
    model = FakeModel(_three_query_outputs(10.0))
    processor = Sam3Processor(model, resolution=14)
    with pytest.raises(ValueError, match="image"):
        processor.reset_all_prompts({})
    image = _real_rgb_image(8, 4)
    state = processor.set_image_batch([image]) if batch else processor.set_image(image)
    state["request"] = 7
    processor.set_text_prompt("shoe", state)
    processor.add_point_prompt([0.5, 0.5], True, state)
    previous = state.copy()
    assert processor.reset_all_prompts(state) is state
    assert state["request"] == 7
    assert {"geometric_prompt", "boxes", "scores", "masks", "semantic_seg"}.isdisjoint(state)
    backbone = _state_mapping(state, "backbone_out")
    assert {"language_features", "language_mask"}.isdisjoint(backbone)
    assert "language_features" in _language_outputs(previous)
    with pytest.raises(ValueError, match="prompt"):
        processor.predict_filtered(state)
    processor.add_point_prompt([0.4, 0.3], True, state)
    assert model.backbone.forward_text_calls[-1] == ["visual"]
    prompt = state["geometric_prompt"]
    assert isinstance(prompt, Prompt) and prompt.point_embeddings.shape[0] == 1
    assert len(model.backbone.forward_image_inputs) == 1


def test_soft_masks_match_upstream_bilinear_then_sigmoid() -> None:
    """Include mixed signs so applying sigmoid before resizing changes the answer."""
    torch = importlib.import_module("torch")
    grid = np.array([[[-6, 2, 1], [5, -3, 0]]], dtype=np.float32)
    expected = torch.nn.functional.interpolate(
        torch.from_numpy(grid[:, None]), size=(5, 7), mode="bilinear", align_corners=False
    ).sigmoid()
    batches = image_processor.MaskBatches(mx.array(grid).astype(mx.bfloat16), 5, 7, 1)
    (block,) = batches.iter_probabilities()
    assert block.dtype == mx.float32
    np.testing.assert_allclose(to_numpy(block), expected.numpy(), rtol=0, atol=1e-6)


def test_soft_masks_follow_filtered_scores_and_reuse_predictions() -> None:
    """An app can consume one mask at a time, including an empty selection."""
    from sam3_mlx import Sam3Processor as PublicProcessor

    model = FakeModel(_three_query_outputs(10.0))
    processor = PublicProcessor(
        model, resolution=14, confidence_threshold=0.5, mask_batch_bytes=128
    )
    state = _prompted_state(processor, (8, 4))
    (detections,) = processor.predict_filtered(state)
    blocks = list(detections.masks.iter_probabilities())
    assert len(blocks) == 2
    assert all(block.shape == (1, 1, 4, 8) and block.dtype == mx.float32 for block in blocks)
    actual = mx.concat(blocks, axis=0)
    expected = mx.sigmoid(mx.array([2.0, 4.0]))
    np.testing.assert_allclose(to_numpy(actual[:, 0, 0, 0]), to_numpy(expected))
    np.testing.assert_array_equal(to_numpy(actual > 0.5), to_numpy(detections.masks.dense()))
    assert len(model.predict_raw_calls) == 1

    processor.confidence_threshold = 1.0
    (empty,) = processor.predict_filtered(state)
    assert list(empty.masks.iter_probabilities()) == []


def test_single_image_results_match_a_batch_of_one() -> None:
    """The single-image state unwraps the same per-image results a batch state lists."""
    model = FakeModel(_three_query_outputs(10.0))
    processor = Sam3Processor(model, resolution=14, confidence_threshold=0.5)
    image = _real_rgb_image(8, 4)

    single = processor.set_text_prompt("shoe", processor.set_image(image))
    batch = processor.set_text_prompt("shoe", processor.set_image_batch([image]))

    for key in ("boxes", "scores", "masks"):
        (batch_value,) = _state_array_list(batch, key)
        np.testing.assert_array_equal(
            to_numpy(_state_array(single, key)), to_numpy(batch_value)
        )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_large_mask_groups_preserve_resize_sigmoid_decisions(dtype: mx.Dtype) -> None:
    """Preserve odd-size masks and sigmoid rounding near zero across short final groups."""
    from sam3_mlx.model.data_misc import interpolate

    logits = mx.reshape(mx.sin(mx.arange(7 * 15, dtype=mx.float32)), (1, 7, 3, 5))
    logits = (logits * 1e-7).astype(dtype)
    model = FakeModel(
        _raw(
            logits=mx.full((1, 7, 1), 30.0),
            boxes=mx.full((1, 7, 4), 0.5),
            masks=logits,
            presence=mx.full((1, 1), 30.0),
        )
    )
    processor = Sam3Processor(model, resolution=14, mask_batch_bytes=4 * 513 * 777 * 2)
    state = processor.predict(_prompted_state(processor, (777, 513)))
    expected = (
        mx.sigmoid(interpolate(logits[0].astype(mx.float32)[:, None], (513, 777))) > 0.5
    )
    observed = _state_array(state, "masks")
    assert observed.dtype == mx.bool_
    np.testing.assert_array_equal(to_numpy(observed), to_numpy(expected))


@pytest.mark.parametrize("size", [(1, 1), (3, 7), (29, 41)])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_mask_batches_keep_pixel_order_on_strided_grids(
    size: tuple[int, int], dtype: mx.Dtype
) -> None:
    """Exercise both reductions and expansion with zero ties and reversed source columns."""
    from sam3_mlx.model.data_misc import interpolate

    grid = np.arange(3 * 11 * 17, dtype=np.float32).reshape(3, 11, 17)
    logits = mx.array((grid % 5 - 2) * 1e-7, dtype=dtype)[:, ::2, ::-1]
    probabilities = mx.sigmoid(interpolate(logits[:, None].astype(mx.float32), size))
    expected = probabilities > 0.5
    batches = image_processor.MaskBatches(logits, *size, batch_bytes=8 * size[0] * size[1])
    actual = mx.concat(list(batches), axis=0)
    np.testing.assert_array_equal(to_numpy(actual), to_numpy(expected))
    soft = mx.concat(list(batches.iter_probabilities()), axis=0)
    np.testing.assert_allclose(to_numpy(soft), to_numpy(probabilities))
    np.testing.assert_array_equal(to_numpy(soft > 0.5), to_numpy(actual))


def test_nonempty_prediction_requires_a_valid_mask_grid() -> None:
    with pytest.raises(ValueError, match="positive height and width"):
        image_processor.MaskBatches(mx.zeros((2, 0, 3)), 5, 7, batch_bytes=280).dense()


_numpy_to_uint8 = cast(
    Callable[[npt.NDArray[np.generic]], npt.NDArray[np.uint8]],
    vars(image_processor)["_numpy_to_uint8"],
)


@given(
    pixels=st.lists(
        st.floats(0.0, 1.0, width=32, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=27,
    ),
    use_float64=st.booleans(),
)
@settings(max_examples=50, deadline=None)
def test_numpy_to_uint8_matches_torchvision_scale_property(
    pixels: list[float], use_float64: bool
) -> None:
    """Unit-float arrays convert via 255.999 scaling without uint8 overflow or drift."""
    torch_module = importlib.import_module("torch")
    v2_module = importlib.import_module("torchvision.transforms.v2")
    to_dtype = _callable_attribute(v2_module, "ToDtype")
    to_image = _callable_attribute(_attribute(v2_module, "functional"), "to_image")
    official = _require_callable(
        to_dtype(_attribute(torch_module, "uint8"), scale=True), "ToDtype"
    )

    usable = len(pixels) - (len(pixels) % 3)
    dtype = np.float64 if use_float64 else np.float32
    array = np.asarray(pixels[:usable], dtype=dtype).reshape(1, usable // 3, 3)

    actual = _numpy_to_uint8(array)
    expected = to_numpy(
        _call_method(_call_method(official(to_image(array)), "permute", 1, 2, 0), "numpy"),
        dtype=np.uint8,
    )
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)
