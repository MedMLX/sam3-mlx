"""Typed adapter for the dynamic MLX safetensors writer used by tests."""

from pathlib import Path
from typing import cast

import mlx.core as mx
from medmlx_core.typing import MlxRuntime


def save_safetensors(path: Path, arrays: dict[str, mx.array]) -> None:
    cast(MlxRuntime, mx).save_safetensors(path, arrays)
