"""Targeted file requests select one instance and report its input-grid bounds."""

import json
from pathlib import Path

import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.weights import cached_weights, weights_revision
from PIL import Image

from sam3_mlx import build_sam3_image_model, load_model, run, runner_outputs
from sam3_mlx.model.sam3_image_processor import Sam3Processor
from tests._paths import MEDICAL_FIXTURE_ROOT


@pytest.mark.parametrize(
    ("resolution", "box_label", "point_label", "with_box", "reason"),
    [
        (336, True, True, True, "1008"),
        (1008, False, True, True, "positive"),
        (1008, True, False, False, "negative"),
    ],
)
def test_invalid_interactive_prompts_fail_before_input_or_weight_access(
    resolution: int, box_label: bool, point_label: bool, with_box: bool, reason: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(InvalidInputError, match=reason):
        run(
            mode="interactive", image_path=tmp_path / "absent.png", output_dir=tmp_path / "out",
            box_cxcywh_normalized=[0.5, 0.5, 0.5, 0.5] if with_box else None,
            box_label=box_label, point_xy_normalized=[0.5, 0.5], point_label=point_label,
            resolution=resolution,
        )


def test_interactive_preflight_checks_box_corners_at_model_precision(tmp_path: Path) -> None:
    """The width is representable in FP32 but the two x coordinates round to the same value."""
    with pytest.raises(InvalidInputError, match="corners"):
        run(
            mode="interactive", image_path=tmp_path / "absent.png", output_dir=tmp_path / "out",
            box_cxcywh_normalized=[0.5, 0.5, 1e-9, 0.2],
        )


def test_interactive_runner_matches_pixel_prompts_and_strict_threshold(tmp_path: Path) -> None:
    """Use the cached head on a nonsquare image to check both coordinate axes."""
    weights, head = cached_weights("sam3"), cached_weights("sam3-interactive")
    if weights is None or head is None:
        pytest.skip("SAM 3 image and interactive weights must be cached locally")
    image = MEDICAL_FIXTURE_ROOT / "chest_xray.jpg"
    with Image.open(image) as source:
        width, height = source.size
    model = build_sam3_image_model(
        checkpoint_path=weights / "model.safetensors", load_from_HF=False,
        enable_inst_interactivity=True, interactive_checkpoint_path=head / "model.safetensors",
    )
    state = Sam3Processor(model).set_image(image)
    point = np.array([[0.25 * width, 0.5 * height]])
    box = np.array([0.05 * width, 0.1 * height, 0.45 * width, 0.9 * height])
    click_masks, click_scores, _ = model.predict_inst(
        state, point_coords=point, point_labels=np.array([1]),
    )
    box_masks, box_scores, _ = model.predict_inst(state, box=box, multimask_output=False)
    clicks = np.array([[0.25, 0.5], [0.75, 0.55]])
    refined, refined_scores, _ = model.predict_inst(
        state, point_coords=clicks * [width, height], point_labels=np.array([1, 0]),
        multimask_output=False,
    )
    del model, state

    with load_model(
        mode="interactive", weights_path=weights, interactive_weights_path=head
    ) as session:
        for index, (masks, scores) in enumerate(
            ((click_masks, click_scores), (box_masks, box_scores))
        ):
            result = session.run(
                image_path=image, output_dir=tmp_path / str(index), confidence_threshold=0.0,
                point_xy_normalized=[0.25, 0.5] if index == 0 else None,
                box_cxcywh_normalized=[0.25, 0.5, 0.4, 0.8] if index == 1 else None,
            )
            selected = int(scores.argmax())
            expected = masks[selected].astype(bool)
            assert expected.any()
            actual = np.load(result["outputs"]["mask"], allow_pickle=False)
            assert actual.dtype == np.bool_
            np.testing.assert_array_equal(actual, expected[None])
            y, x = np.where(expected)
            details = result["details"]
            assert details["scores"] == [float(scores[selected])]
            assert details["boxes_xyxy"] == [[x.min(), y.min(), x.max() + 1, y.max() + 1]]
            assert details["score_type"] == "predicted_iou"
            assert details["interactive_weights_revision"] == weights_revision(head)

        correction = session.run(
            image_path=image, output_dir=tmp_path / "correction", confidence_threshold=0.0,
            point_xy_normalized=clicks.tolist(), point_label=[True, False],
        )
        assert correction["details"]["point_xy_normalized"] == clicks.tolist()
        assert correction["details"]["point_label"] == [True, False]
        assert correction["details"]["scores"] == refined_scores.tolist()
        np.testing.assert_array_equal(
            np.load(correction["outputs"]["mask"], allow_pickle=False), refined.astype(bool)
        )

        empty = session.run(
            video_path=image, output_dir=tmp_path / "empty",
            box_cxcywh_normalized=[0.25, 0.5, 0.4, 0.8],
            confidence_threshold=float(box_scores[0]), save_union_mask=True,
        )
        assert empty["details"]["object_ids"] == []
        assert empty["details"]["boxes_xyxy"] == empty["details"]["scores"] == []
        assert np.load(empty["outputs"]["mask"], allow_pickle=False).shape == (0, height, width)
        with Image.open(empty["outputs"]["union_mask"]) as union:
            assert union.size == (width, height) and union.getextrema() == (0, 0)
        retry = session.refine(
            output_dir=tmp_path / "retry", point_xy_normalized=[0.25, 0.5],
        )
        assert retry["details"]["refinements"] == [{"previous_clicks": 0, "used_mask": False}]
        assert retry["details"]["frame_index"] == 0


def test_refine_reuses_only_the_last_published_mask_for_unchanged_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare a corrected single-click mask against the predictor's native feedback path."""
    weights, head = cached_weights("sam3"), cached_weights("sam3-interactive")
    if weights is None or head is None:
        pytest.skip("SAM 3 image and interactive weights must be cached locally")
    image = tmp_path / "image.jpg"
    original = (MEDICAL_FIXTURE_ROOT / "chest_xray.jpg").read_bytes()
    image.write_bytes(original)
    with Image.open(image) as source:
        width, height = source.size
    model = build_sam3_image_model(
        checkpoint_path=weights / "model.safetensors", load_from_HF=False,
        enable_inst_interactivity=True, interactive_checkpoint_path=head / "model.safetensors",
    )
    state = Sam3Processor(model).set_image(image)
    clicks = np.array([[0.25, 0.5], [0.75, 0.55], [0.35, 0.6]])
    pixels = clicks * [width, height]
    _, scores, low = model.predict_inst(
        state, point_coords=pixels[:1], point_labels=np.array([1]),
    )
    best = int(scores.argmax())
    masks, scores, _ = model.predict_inst(
        state, point_coords=pixels, point_labels=np.array([1, 0, 1]),
        mask_input=low[best : best + 1], multimask_output=False,
    )
    del model, state

    def fail_write(*_args: object) -> None:
        raise OSError("disk full")

    out = tmp_path / "refined"
    linked = tmp_path / "selected.jpg"
    linked.symlink_to(image)
    with load_model(
        mode="interactive", weights_path=weights, interactive_weights_path=head
    ) as session:
        with pytest.raises(RuntimeError, match="interactive"):
            session.refine(output_dir=out, point_xy_normalized=[0.3, 0.5])
        first = session.run(
            image_path=linked, output_dir=tmp_path / "first",
            save_union_mask=True,
            point_xy_normalized=clicks[0].tolist(), confidence_threshold=0.0,
        )
        image.write_bytes((MEDICAL_FIXTURE_ROOT / "dermoscopy_isic_0000000.jpg").read_bytes())
        with pytest.raises(InvalidInputError, match="changed"):
            session.refine(output_dir=out, point_xy_normalized=[0.1, 0.1])
        image.write_bytes(original)
        linked.unlink()
        linked.symlink_to(MEDICAL_FIXTURE_ROOT / "dermoscopy_isic_0000000.jpg")
        with pytest.raises(InvalidInputError, match="changed"):
            session.refine(output_dir=out, point_xy_normalized=[0.1, 0.1])
        linked.unlink()
        linked.symlink_to(image)
        with monkeypatch.context() as edit:
            edit.setattr(runner_outputs, "_write_masks", fail_write)
            with pytest.raises(OSError, match="disk full"):
                session.refine(output_dir=out, point_xy_normalized=[0.15, 0.2])
            with pytest.raises(OSError, match="disk full"):
                session.run(
                    image_path=MEDICAL_FIXTURE_ROOT / "dermoscopy_isic_0000000.jpg",
                    point_xy_normalized=[0.5, 0.5], output_dir=out,
                )
        result = session.refine(
            output_dir=out, point_xy_normalized=clicks[1:].tolist(), point_label=[False, True],
        )
        details = json.loads(Path(result["outputs"]["detections"]).read_text())
        assert details["refinements"] == [{"previous_clicks": 1, "used_mask": True}]
        assert details["point_xy_normalized"] == clicks.tolist()
        assert details["point_label"] == [True, False, True]
        assert details["scores"] == scores.tolist()
        np.testing.assert_array_equal(np.load(result["outputs"]["mask"]), masks.astype(bool))
        with Image.open(result["outputs"]["union_mask"]) as union:
            np.testing.assert_array_equal(np.asarray(union), masks.astype(bool)[0] * 255)
        new = session.run(
            image_path=image, output_dir=tmp_path / "again",
            save_union_mask=True,
            point_xy_normalized=clicks[0].tolist(), confidence_threshold=0.0,
        )
        assert new["details"] == first["details"]
        np.testing.assert_array_equal(
            np.load(new["outputs"]["mask"]), np.load(first["outputs"]["mask"])
        )
    with pytest.raises(RuntimeError, match="closed"):
        session.refine(output_dir=out, point_xy_normalized=[0.1, 0.1])
