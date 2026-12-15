"""Shared MLX runtime boundaries for synchronization and host export."""

from __future__ import annotations

import os
from typing import Protocol, cast, overload, runtime_checkable

import mlx.core as mx
import numpy as np
from medmlx_core import runtime as core_runtime
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import ArrayTree, MlxRuntime
from numpy.typing import DTypeLike, NDArray

_CACHE_LIMIT_ENV = "MEDMLX_MLX_CACHE_LIMIT_MB"
_GIB = 1 << 30
_MIB = 1 << 20
_applied_cache_key: tuple[int, str | None] | None = None


@runtime_checkable
class _CacheLimitRuntime(Protocol):
    def apply_default_cache_limit(self, mx: MlxRuntime | None = None) -> int | None: ...


def apply_cache_limit(runtime: MlxRuntime | None = None) -> int | None:
    """Apply medmlx-core's default MLX cache limit, with a bounded fallback on core <0.3.8."""
    global _applied_cache_key
    target_runtime = cast(MlxRuntime, mx) if runtime is None else runtime
    raw = os.environ.get(_CACHE_LIMIT_ENV)
    key = (id(target_runtime), raw)
    if key == _applied_cache_key:
        return None
    if isinstance(core_runtime, _CacheLimitRuntime):
        limit = core_runtime.apply_default_cache_limit(target_runtime)
        _applied_cache_key = key
        return limit
    if raw is not None and raw.strip():
        text = raw.strip().casefold()
        if text in {"off", "unlimited", "none"}:
            _applied_cache_key = key
            return None
        if not (text.isascii() and text.isdigit()):
            raise InvalidInputError(
                f"{_CACHE_LIMIT_ENV} must be a non-negative integer (MiB) or "
                f"'unlimited'; got {raw!r}"
            )
        target = int(text) * _MIB
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            total = 0
        if total <= 0:
            target = _GIB
        elif total <= 24 * _GIB:
            target = 512 * _MIB
        elif total <= 48 * _GIB:
            target = _GIB
        else:
            target = 2 * _GIB
    target_runtime.set_cache_limit(target)
    _applied_cache_key = key
    return target


def mlx_array(
    value: mx.array | NDArray[np.generic], dtype: mx.Dtype | None = None
) -> mx.array:
    """Construct an MLX array from MLX or NumPy data through NumPy's DLPack API."""

    if isinstance(value, np.ndarray):
        # NumPy arrays implement DLPack; MLX's constructor stub omits ndarray.
        return mx.array(cast("mx.DLPackCompatible", value), dtype=dtype)
    return mx.array(value, dtype=dtype)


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
