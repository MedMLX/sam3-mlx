from __future__ import annotations

import warnings

from mlx import nn

from sam3_mlx.checkpoint_mapping import flatten_model_parameters
from sam3_mlx.model.sam1_task_predictor import SAM3InteractiveImagePredictor
from sam3_mlx.model.sam3_image import Sam3Image
from sam3_mlx.model_builder import build_sam3_image_model


def _parameter_contract(model: nn.Module) -> tuple[int, int]:
    parameters = flatten_model_parameters(model)
    return (
        len(parameters),
        sum(int(value.size) for value in parameters.values()),
    )


def _build_characterized_image_model() -> Sam3Image:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_sam3_image_model(
            load_from_HF=False,
            enable_inst_interactivity=False,
            compile=False,
        )


def test_image_builder_parameter_contract_is_frozen() -> None:
    model = _build_characterized_image_model()

    assert model.inst_interactive_predictor is None
    assert _parameter_contract(model) == (1379, 841_690_422)


def test_interactive_head_parameter_names_and_shapes_are_frozen() -> None:
    """The converted interactive head file depends on these names and shapes."""
    head = SAM3InteractiveImagePredictor()
    parameters = flatten_model_parameters(head)

    assert _parameter_contract(head) == (149, 4_221_841)
    assert any(key.startswith("model.sam_mask_decoder.") for key in parameters)
    assert any(key.startswith("model.sam_prompt_encoder.") for key in parameters)
