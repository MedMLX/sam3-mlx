"""Shared MLX runtime boundaries for synchronization and host export."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Concatenate, cast, overload

import mlx.core as mx
import numpy as np
from medmlx_core.typing import ArrayTree, MlxRuntime
from mlx import nn
from numpy.typing import DTypeLike, NDArray


def compile_method[T: nn.Module, **P, R](
    owner: T, method: Callable[Concatenate[T, P], R]
) -> Callable[P, R]:
    """Compile ``method`` for a module that caches the result, without keeping it alive.

    The child modules are live inputs, so weights updated in place take effect. The owner
    is held weakly and its state is copied, because a module's ``state`` is the module
    itself: capturing it in a graph cached on the owner forms a cycle that retains the
    weights until Python's cyclic collection.
    """
    owner_name = type(owner).__name__
    reference = weakref.ref(owner)

    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        target = reference()
        if target is None:
            raise ReferenceError(f"{owner_name} has been garbage collected")
        return method(target, *args, **kwargs)

    return mx.compile(call, inputs=dict(cast("dict[str, object]", owner)))


def scalar_int(value: mx.array) -> int:
    """Read a real MLX scalar as an integer at an explicit sync boundary."""

    item = value.item()
    if isinstance(item, complex):
        raise TypeError("Expected a real MLX scalar")
    return int(item)


def evaluate_boundary(*values: object) -> None:
    """Evaluate MLX arrays or nested array trees at a named runtime boundary."""

    if values:
        cast(MlxRuntime, mx).eval(*cast(tuple[ArrayTree, ...], values))


@overload
def to_numpy[ScalarT: np.generic](
    value: object, *, dtype: type[ScalarT] | np.dtype[ScalarT]
) -> NDArray[ScalarT]:
    """Convert a value to a NumPy array of ``dtype`` at the explicit host boundary."""
    ...


@overload
def to_numpy(
    value: mx.array | bool | int | float, *, dtype: None = None
) -> NDArray[np.number | np.bool_]:
    """Convert an MLX array or Python scalar at the explicit host boundary."""
    ...


@overload
def to_numpy[ScalarT: np.generic](
    value: NDArray[ScalarT], *, dtype: None = None
) -> NDArray[ScalarT]:
    """Return a NumPy array unchanged."""
    ...


@overload
def to_numpy(value: object, *, dtype: None = None) -> NDArray[np.generic]:
    """Convert another array-like value at the explicit host boundary."""
    ...


def to_numpy(value: object, *, dtype: DTypeLike | None = None) -> NDArray[np.generic]:
    """Convert to NumPy at an explicit host boundary.

    MLX arrays are evaluated by the conversion, so this blocks until the device
    work that produced ``value`` completes. A NumPy input is returned without a
    copy unless ``dtype`` changes it.
    """

    array = cast(NDArray[np.generic], np.asarray(value))
    return array if dtype is None else array.astype(dtype, copy=False)
