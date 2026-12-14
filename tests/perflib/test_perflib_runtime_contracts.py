from __future__ import annotations

import mlx.core as mx
import numpy as np
from scipy.ndimage import label as scipy_label

from sam3_mlx.mlx_runtime import to_numpy
from sam3_mlx.perflib.small_components import small_components


def test_device_area_filter_matches_scipy_on_strided_planes() -> None:
    """Check dense runs, diagonal joins, separate planes and one-pixel borders."""
    rng = np.random.default_rng(222)
    data = np.zeros((6, 1, 73, 119), dtype=np.int32)
    data[1] = -1
    data[2, :, ::2, ::2] = 1
    data[3, :, ::2, :] = 1
    data[3, :, 1::4, 0] = 1
    data[3, :, 3::4, -1] = 1
    data[4:] = rng.random(data[4:].shape) < 0.41
    structure = np.ones((3, 3), dtype=np.bool_)
    for plane in (data, data[:, :, :1, :], data[:, :, :, :1]):
        reversed_plane = plane[..., ::-1] != 0
        counts = np.zeros(reversed_plane.shape, dtype=np.int64)
        for index, image in enumerate(reversed_plane[:, 0]):
            image_labels, _ = scipy_label(image, structure=structure)
            sizes = np.bincount(image_labels.ravel(), minlength=1)
            sizes[0] = 0
            counts[index, 0] = sizes[image_labels]
        for cutoff in (1, 15, 256):
            selected = small_components(mx.array(plane != 0)[..., ::-1], cutoff)
            np.testing.assert_array_equal(
                to_numpy(selected), reversed_plane & (counts <= cutoff)
            )
