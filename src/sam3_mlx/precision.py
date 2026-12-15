"""Explicit image-runtime precision policies and dtype boundaries."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal, Protocol, cast

from medmlx_core.errors import InvalidInputError
from medmlx_core.precision_tiers import (
    Precision as TierPrecision,
)
from medmlx_core.precision_tiers import (
    cast_visual_input as _cast_tier_visual_input,
)
from medmlx_core.precision_tiers import (
    check_matmul_precision as _check_tier_matmul_precision,
)
from medmlx_core.precision_tiers import (
    copy_layer,
    precision_layers,
)
from medmlx_core.precision_tiers import (
    request_precision as _request_tier_precision,
)

if TYPE_CHECKING:
    import mlx.core as mx
    from medmlx_core.typing import MlxRuntime
    from mlx import nn

type PrecisionPolicy = Literal["fp32", "tf32", "bf16"]


class _PolicyTarget(Protocol):
    precision: PrecisionPolicy
    compute_dtype: object

    def update_modules(self, modules: object) -> object: ...

_POLICY_TO_TIER: dict[PrecisionPolicy, TierPrecision] = {
    "fp32": "source-fp32",
    "tf32": "tf32",
    "bf16": "fast-bf16",
}


def parse_precision(value: object) -> PrecisionPolicy:
    """Validate a precision name without loading MLX during MedMLX preflight.

    Raises:
        ValueError: The value is not ``"fp32"``, ``"tf32"`` or ``"bf16"``.
    """
    for policy in _POLICY_TO_TIER:
        if value == policy:
            return policy
    raise ValueError(f"precision must be 'fp32', 'tf32' or 'bf16'; got {value!r}")


def request_matmul_precision(policy: PrecisionPolicy) -> None:
    """Ask MLX for TF32 float32 products when ``policy`` is ``"tf32"``.

    MLX reads ``MLX_ENABLE_TF32`` at the process's first float32 product and
    keeps that choice, so this must run before that product; the shared MedMLX
    import defaults the variable to ``"0"``. Other policies leave it unchanged.
    """
    _request_tier_precision(_POLICY_TO_TIER[policy])


def check_matmul_precision(policy: PrecisionPolicy) -> None:
    """Require the process's float32 matmul precision to match ``policy``.

    ``"tf32"`` needs reduced products to be active; ``"fp32"`` and ``"bf16"``
    (whose FP32 layers are part of its policy) need full ones.

    Raises:
        ValueError: The process-wide setting disagrees with ``policy``.
    """
    import mlx.core as mx

    tier = _POLICY_TO_TIER[policy]
    try:
        _check_tier_matmul_precision(tier, cast("MlxRuntime", mx))
    except InvalidInputError as exc:
        raise InvalidInputError(str(exc).replace(repr(tier), repr(policy))) from exc


def compute_dtype_for_policy(policy: PrecisionPolicy) -> mx.Dtype:
    """Return the matrix/convolution compute dtype after applying the policy.

    BF16 follows CUDA autocast for the backbone and detector, retaining FP32
    residual parameters, normalization, and decoder feed-forward layers. The
    segmentation head stays FP32 to stabilize mask-logit zero crossings.
    """
    import mlx.core as mx

    return mx.bfloat16 if policy == "bf16" else mx.float32


def dtype_name(dtype: mx.Dtype) -> str:
    """Return the unqualified name of an MLX dtype."""
    return str(dtype).rsplit(".", 1)[-1]


def model_precision(model: object) -> PrecisionPolicy:
    """Return the policy recorded on ``model`` (``"fp32"`` if none was applied)."""
    return cast(PrecisionPolicy, getattr(model, "precision", "fp32"))


def cast_visual_input(image: mx.array, policy: PrecisionPolicy) -> mx.array:
    """Cast a normalized FP32 image exactly once at the visual-model boundary."""
    import mlx.core as mx

    return _cast_tier_visual_input(
        image, _POLICY_TO_TIER[policy], mx=cast("MlxRuntime", mx)
    )


def apply_precision_policy(model: nn.Module, policy: PrecisionPolicy) -> None:
    """Cast ``model`` in place to ``policy`` after weights load and before compilation.

    Records ``precision`` and ``compute_dtype`` on the model and drops any compiled
    graphs so they are rebuilt at the new dtype. BF16 keeps FP32 source weights
    for everything except the autocast projections, which cast their inputs to
    the BF16 weight dtype.
    """
    import mlx.core as mx

    model.set_dtype(mx.float32)
    _configure_autocast_layers(model, bf16=policy == "bf16")
    target = cast(_PolicyTarget, model)
    target.precision = policy
    target.compute_dtype = compute_dtype_for_policy(policy)
    for owner in (model, getattr(model, "backbone", None)):
        for name in ("clear_compiled_visual", "clear_compiled_grounding"):
            clearer = getattr(owner, name, None)
            if callable(clearer):
                clearer()
    for submodule in cast(Iterable[object], model.modules()):
        clearer = getattr(submodule, "clear_compiled", None)
        if callable(clearer):
            clearer()


def _configure_autocast_layers(model: nn.Module, *, bf16: bool) -> None:
    """Select projection and normalization implementations for the precision policy."""
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_unflatten

    from sam3_mlx.model.decoder import TransformerDecoderLayer
    from sam3_mlx.model.maskformer_segmentation import UniversalSegmentationHead

    modules = list(cast(Iterable[tuple[str, nn.Module]], model.named_modules()))
    fp32_projections: set[int] = set()
    for _, module in modules:
        if bf16 and isinstance(module, TransformerDecoderLayer):
            fp32_projections.update((id(module.linear1), id(module.linear2)))
        if bf16 and isinstance(module, UniversalSegmentationHead):
            fp32_projections.update(
                id(child) for child in cast(Iterable[object], module.modules())
            )
    layers = precision_layers(mx=cast("MlxRuntime", mx))
    implementations: dict[type[nn.Module], type[nn.Module]] = {
        nn.Linear: cast(type[nn.Module], layers.linear),
        nn.Conv2d: cast(type[nn.Module], layers.conv2d),
        nn.ConvTranspose2d: cast(type[nn.Module], layers.conv_transpose2d),
        nn.LayerNorm: cast(type[nn.Module], layers.layer_norm),
        nn.GroupNorm: cast(type[nn.Module], layers.group_norm),
        nn.GELU: cast(type[nn.Module], layers.gelu),
    }
    if not bf16:
        # FP32 restores the plain layers a previous BF16 policy replaced.
        implementations = {value: key for key, value in implementations.items()}
    replacements: list[tuple[str, nn.Module]] = []
    for name, module in modules:
        implementation = implementations.get(type(module))
        replacement = copy_layer(module, implementation) if implementation else module
        if (
            bf16
            and id(module) not in fp32_projections
            and isinstance(replacement, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d))
        ):
            replacement.set_dtype(mx.bfloat16)
        if replacement is not module:
            replacements.append((name, replacement))
    cast(_PolicyTarget, model).update_modules(tree_unflatten(replacements))
