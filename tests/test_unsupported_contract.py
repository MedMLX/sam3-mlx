"""Tests for the public Sam3MlxUnsupportedError exception contract."""

from __future__ import annotations

import pytest

import sam3_mlx
from sam3_mlx import Sam3MlxUnsupportedError


def test_unsupported_error_contract() -> None:
    """Sam3MlxUnsupportedError subclasses NotImplementedError with structured fields."""
    assert sam3_mlx.Sam3MlxUnsupportedError is Sam3MlxUnsupportedError

    err = Sam3MlxUnsupportedError(
        "sam3_mlx.example",
        reason="optional-dependency",
        alternative="sam3_mlx.native",
        detail="This upstream path is not ported.",
    )
    assert isinstance(err, NotImplementedError)
    assert err.feature == "sam3_mlx.example"
    assert err.reason == "optional-dependency"
    assert err.alternative == "sam3_mlx.native"
    assert err.detail == "This upstream path is not ported."
    assert isinstance(err.upstream_commit, str) and len(err.upstream_commit) == 40
    assert str(err).endswith(f"Upstream source commit: {err.upstream_commit}.")

    with pytest.raises(ValueError, match="Unknown unsupported reason"):
        Sam3MlxUnsupportedError("sam3_mlx.bad", reason="invalid-reason")
