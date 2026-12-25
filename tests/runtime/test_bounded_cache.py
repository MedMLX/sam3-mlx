import gc

import mlx.core as mx
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from sam3_mlx.mlx_runtime import evaluate_boundary, to_numpy
from sam3_mlx.model.bounded_cache import BoundedLRUCache
from sam3_mlx.model.position_encoding import PositionEmbeddingSine
from sam3_mlx.model.sam3_image_processor import MaskBatches


def test_soft_mask_iterator_releases_resized_logits_while_paused() -> None:
    """Only the caller should own a full-resolution buffer after evaluating a block."""
    logits = mx.ones((2, 8, 16), dtype=mx.float32)
    evaluate_boundary(logits)
    side = 1024
    batches = MaskBatches(logits, side, side, batch_bytes=4 * side * side)
    blocks = batches.iter_probabilities()
    gc.collect()
    before = mx.get_active_memory()
    block = next(blocks)
    evaluate_boundary(block)
    assert mx.get_active_memory() - before < 2 * block.nbytes
    del block
    gc.collect()
    assert mx.get_active_memory() - before < batches.batch_bytes


def test_bounded_lru_cache_evicts_least_recently_used() -> None:
    cache = BoundedLRUCache[int, str](maxsize=2)
    cache[1] = "a"
    cache[2] = "b"
    assert cache.get(1) == "a"  # refresh 1
    cache[3] = "c"
    assert cache.get(2) is None
    assert cache.get(1) == "a"
    assert cache.get(3) == "c"
    cache.clear()
    assert cache.get(1) is None


def test_position_encoding_cache_is_bounded() -> None:
    pos = PositionEmbeddingSine(num_pos_feats=8, cache_size=2)
    for height, width in ((4, 4), (8, 8), (16, 16)):
        out = pos(mx.zeros((1, 1, height, width), dtype=mx.float32))
        evaluate_boundary(out)
        assert out.shape == (1, 8, height, width)
    assert pos.cache.get((4, 4)) is None
    assert pos.cache.get((8, 8)) is not None
    assert pos.cache.get((16, 16)) is not None


def test_position_encoding_cache_keeps_one_grid_for_a_batched_miss() -> None:
    """A batch-8 miss caches one unbatched grid, not a view into the batch buffer."""
    channels, side = 64, 32
    grid_bytes = channels * side * side * 4
    pos = PositionEmbeddingSine(num_pos_feats=channels)
    gc.collect()
    mx.clear_cache()
    before = mx.get_active_memory()

    batched = pos((8, channels, side, side))
    batched_np = to_numpy(batched)
    del batched
    gc.collect()
    mx.clear_cache()
    # The old cache kept the whole batch-8 graph (32 grids here) alive.
    assert mx.get_active_memory() - before < 2 * grid_bytes

    single = to_numpy(pos((1, channels, side, side)))
    np.testing.assert_array_equal(batched_np, np.repeat(single, 8, axis=0))


@given(
    maxsize=st.integers(1, 16),
    ops=st.lists(
        st.tuples(
            st.sampled_from(["set", "get", "clear"]),
            st.integers(0, 24),
            st.integers(-100, 100),
        ),
        min_size=1,
        max_size=80,
    ),
)
@settings(max_examples=50, deadline=None)
def test_bounded_lru_cache_never_exceeds_maxsize(
    maxsize: int, ops: list[tuple[str, int, int]]
) -> None:
    """``BoundedLRUCache`` never exceeds ``maxsize`` and preserves LRU eviction order."""
    cache = BoundedLRUCache[int, int](maxsize=maxsize)
    oracle: dict[int, int] = {}

    for op, key, value in ops:
        if op == "set":
            cache[key] = value
            oracle.pop(key, None)
            oracle[key] = value
            while len(oracle) > maxsize:
                oracle.pop(next(iter(oracle)))
        elif op == "get":
            got = cache.get(key)
            expected = oracle.pop(key, None)
            if expected is not None:
                oracle[key] = expected
            assert got == expected
        else:
            cache.clear()
            oracle.clear()
        assert len(cache) <= maxsize
        for k in list(oracle):
            assert cache.get(k) == oracle[k]
