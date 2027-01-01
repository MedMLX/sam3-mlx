import mlx.core as mx
import numpy as np
import pytest

from sam3_mlx.mlx_runtime import to_numpy
from sam3_mlx.model.sam1_task_predictor import postprocess_masks
from tests._interactive_fixtures import interactive_features, interactive_predictor


def test_predict_box_only_returns_original_size_mask_and_low_res_logits() -> None:
    masks, scores, low_res = interactive_predictor().predict(
        interactive_features(),
        (12, 20),
        box=np.array([2.0, 3.0, 15.0, 10.0]),
        multimask_output=False,
    )

    assert masks.shape == (1, 12, 20)
    assert scores.shape == (1,)
    assert low_res.shape == (1, 288, 288)
    assert set(np.unique(masks)) <= {0.0, 1.0}
    assert np.isfinite(scores).all() and np.isfinite(low_res).all()


def test_interactive_prompts_reject_misaligned_objects_and_invalid_values() -> None:
    """Wrong label counts and mask batches must never silently change an object."""
    predictor = interactive_predictor()
    features = interactive_features()
    points = np.array([[3, 4], [8, 7]])
    with pytest.raises(ValueError, match="point_labels"):
        predictor.predict(features, (12, 20), point_coords=np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="point_labels"):
        predictor.predict(features, (12, 20), point_labels=np.array([1]))
    for labels in (np.array([1]), np.array([0, 0.5]), np.array([1, np.nan])):
        with pytest.raises(ValueError, match="point_labels"):
            predictor.predict(features, (12, 20), point_coords=points, point_labels=labels)
    with pytest.raises(ValueError, match="prompt sets"):
        predictor.predict(
            features, (12, 20), point_coords=points, point_labels=np.array([1, 0]),
            box=np.array([[2, 1, 6, 8], [7, 2, 11, 10]]),
        )
    for box in (
        points, np.array([2, 2, 2, 9]), np.array([1, 2, np.inf, 9]), np.array([0, 0, 1e99, 9]),
        np.array([2, 2, 2 + 1e-10, 9]),
    ):
        with pytest.raises(ValueError, match="box"):
            predictor.predict(features, (12, 20), box=box)
    with pytest.raises(ValueError, match="Normalized"):
        predictor.predict(
            features, (12, 20), point_coords=points, point_labels=np.array([0, 1]),
            normalize_coords=False,
        )
    for shape in ((1, 289, 288), (3, 1, 288, 288)):
        with pytest.raises(ValueError, match="mask_input"):
            predictor.predict(
                features, (12, 20), mask_input=np.zeros(shape, dtype=np.float32),
                point_coords=points, point_labels=np.array([1, 0]),
            )


def test_nonfinite_interactive_output_is_detected_before_thresholding() -> None:
    features = interactive_features()
    features[-1] = mx.full(features[-1].shape, float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        interactive_predictor().predict(features, (12, 20), box=np.array([2, 4, 9, 11]))


def test_hole_cutoff_counts_diagonal_neighbors_per_candidate() -> None:
    """A diagonal 257th pixel prevents filling without affecting another object's mask."""
    logits = np.ones((2, 3, 24, 27), dtype=np.float32)
    logits[:, :, :16, :16] = -1
    logits[0, 1, 16, 16] = 0
    logits[1, 2, 16, 16] = -0.5
    logits[:, :, 21:, 24:] = -2
    expected = logits.copy()
    expected[:, :, :16, :16] = 10
    expected[0, 1, :17, :17] = logits[0, 1, :17, :17]
    expected[1, 2, :17, :17] = logits[1, 2, :17, :17]
    expected[:, :, 21:, 24:] = 10
    actual = postprocess_masks(mx.array(logits), (24, 27))
    np.testing.assert_array_equal(to_numpy(actual), expected)


def test_binary_interactive_masks_use_the_sign_of_the_resized_logit() -> None:
    """Near zero the interactive decision can differ from thresholding a rounded sigmoid."""
    rng = np.random.default_rng(739)
    values = rng.normal(0, 1e-7, size=(2, 3, 43, 61)).astype(np.float32)
    values[0, 0] = 1e-8
    logits = mx.array(values)[:, :, ::-1, :]
    resized = postprocess_masks(logits, (121, 163))
    binary = postprocess_masks(logits, (121, 163), binary=True)
    np.testing.assert_array_equal(to_numpy(binary), to_numpy(resized) > 0)
    assert to_numpy(binary[0, 0]).all()
