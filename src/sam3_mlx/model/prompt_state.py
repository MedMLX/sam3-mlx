"""Shared prompt state and score validation for image, file and video requests."""

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import cast

import numpy as np
from medmlx_core.errors import InvalidInputError

ProcessorState = dict[str, object]
type PointInput = Sequence[float] | Sequence[Sequence[float]]
type PointLabels = bool | Sequence[bool]


def prompt_values(values: object, name: str, *, allow_empty: bool = False) -> np.ndarray:
    """Check numeric prompt values before narrowing coordinates or logits to FP32."""
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or (not allow_empty and not array.size):
        raise ValueError(f"{name} must contain numeric coordinates or logits")
    if not np.isfinite(array).all() or (
        array.dtype.kind == "f"
        and array.itemsize > 4
        and np.any(np.abs(array) > np.finfo(np.float32).max)
    ):
        raise ValueError(f"{name} must contain finite values in the float32 range")
    return array


def fresh_prompt_state(encoding: ProcessorState) -> ProcessorState:
    """Isolate prompt fields and language features while sharing image tensors."""
    state = encoding.copy()
    if "backbone_out" in state:
        state["backbone_out"] = dict(cast(Mapping[str, object], state["backbone_out"]))
    return state


def validate_threshold(value: object, name: str = "confidence_threshold") -> float:
    """Require a finite score threshold, including either endpoint; errors use ``name``."""
    message = f"{name} must be between 0 and 1"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise InvalidInputError(message)
    try:
        threshold = float(value)
    except OverflowError as error:
        raise InvalidInputError(message) from error
    if not 0 <= threshold <= 1:
        raise InvalidInputError(message)
    return threshold
