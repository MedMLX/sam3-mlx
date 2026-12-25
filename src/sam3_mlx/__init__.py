# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""MLX port of SAM 3; public builders are imported lazily on first attribute access."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from typing import TYPE_CHECKING

from sam3_mlx.medmlx import load_model, run

if TYPE_CHECKING:
    from sam3_mlx.model.sam3_image_processor import Sam3Processor
    from sam3_mlx.model_builder import (
        build_sam3_image_model,
        build_sam3_predictor,
        build_sam3_video_model,
        build_sam3_video_predictor,
    )

# Upstream facebookresearch/sam3 commit the port was checked against.
_UPSTREAM_COMMIT = "2814fa619404a722d03e9a012e083e4f293a4e53"
_UNSUPPORTED_REASONS = frozenset({"optional-dependency"})


class Sam3MlxUnsupportedError(NotImplementedError):
    """Raised when an upstream SAM3 feature has no MLX implementation."""

    def __init__(
        self,
        feature: str,
        *,
        reason: str,
        alternative: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Record a recognized unsupported-feature reason and optional guidance."""
        if reason not in _UNSUPPORTED_REASONS:
            known = ", ".join(sorted(_UNSUPPORTED_REASONS))
            raise ValueError(
                f"Unknown unsupported reason {reason!r}; use one of: {known}."
            )
        self.feature = feature
        self.reason = reason
        self.alternative = alternative
        self.detail = detail
        self.upstream_commit = _UPSTREAM_COMMIT

        message = f"{feature} is not supported in sam3_mlx ({reason})."
        if detail:
            message = f"{message} {detail}"
        if alternative:
            message = f"{message} Use {alternative} instead."
        super().__init__(f"{message} Upstream source commit: {_UPSTREAM_COMMIT}.")


try:
    __version__ = _package_version("sam3-mlx")
except PackageNotFoundError:
    __version__ = "0+unknown"

# Lazy exports keep ``import sam3_mlx`` from loading MLX and the model code.
_LAZY_EXPORTS = {
    "Sam3Processor": "sam3_mlx.model.sam3_image_processor",
    "build_sam3_image_model": "sam3_mlx.model_builder",
    "build_sam3_predictor": "sam3_mlx.model_builder",
    "build_sam3_video_model": "sam3_mlx.model_builder",
    "build_sam3_video_predictor": "sam3_mlx.model_builder",
}

__all__ = [
    "Sam3MlxUnsupportedError",
    "Sam3Processor",
    "build_sam3_image_model",
    "build_sam3_predictor",
    "build_sam3_video_model",
    "build_sam3_video_predictor",
    "load_model",
    "run",
]


def __getattr__(name: str) -> object:
    """Import a lazily exported builder on first access."""
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name}")
    return getattr(import_module(module), name)


def __dir__() -> list[str]:
    """Include lazily exported symbols in the package directory listing."""
    return sorted(set(globals()) | set(__all__))
