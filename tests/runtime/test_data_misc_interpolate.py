import importlib

import mlx.core as mx
import numpy as np
import pytest

from sam3_mlx.mlx_runtime import to_numpy
from sam3_mlx.model.data_misc import interpolate


@pytest.mark.parametrize("size", [(3, 2), (9, 13), (5, 4)])
def test_interpolate_bilinear_matches_torch(size: tuple[int, int]) -> None:
    torch = importlib.import_module("torch")
    input_np = np.linspace(-2.0, 3.0, num=2 * 3 * 5 * 4, dtype=np.float32).reshape(
        2, 3, 5, 4
    )

    expected = torch.nn.functional.interpolate(
        torch.from_numpy(input_np), size=size, mode="bilinear", align_corners=False
    ).numpy()
    observed = interpolate(mx.array(input_np, dtype=mx.float32), size=size)

    np.testing.assert_allclose(to_numpy(observed), expected, rtol=0.0, atol=1e-6)


def test_interpolate_empty_input_returns_zeros_of_the_output_shape() -> None:
    empty = mx.zeros((2, 3, 0, 5), dtype=mx.float32)

    assert interpolate(empty, size=(8, 7)).shape == (2, 3, 8, 7)
    with pytest.raises(ValueError):
        interpolate(mx.zeros((0, 0, 2, 2), dtype=mx.float32), size=(4, 4))
