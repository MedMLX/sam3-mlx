"""Exact eight-connected area filtering on the Metal device."""

from collections.abc import Callable
from functools import lru_cache
from typing import cast

from medmlx_core.typing import MetalKernel
import mlx.core as mx


@lru_cache(maxsize=1)
def _join_tiles() -> MetalKernel:
    """Build a forest with one node per 2×2 tile, including partial border tiles.

    All active pixels in a tile touch under eight-connectivity. An edge to
    another tile still requires a pair of touching pixels across the boundary.
    """
    return cast(
        MetalKernel,
        mx.fast.metal_kernel(
            name="sam3_tile_components",
            input_names=["active"],
            output_names=["links", "pop"],
            atomic_outputs=True,
            header="""
                inline void sam3_join(device atomic_uint* links, uint a, uint b) {
                    // Zero is a root. Complemented indices let atomic max keep
                    // the smaller parent. Reconcile any displaced edge below hi.
                    while (a != b) {
                        uint hi = max(a, b), lo = min(a, b);
                        uint prior = atomic_fetch_max_explicit(links + hi, ~lo, memory_order_relaxed);
                        if (!prior) break;
                        a = ~prior;
                        b = lo;
                    }
                }
            """,
            source="""
                uint w = active_shape[2], h = active_shape[1];
                uint bx = thread_position_in_grid.x, by = thread_position_in_grid.y;
                uint z = thread_position_in_grid.z;
                uint x = bx * 2, y = by * 2;
                uint i = (z * h + y) * w + x;
                bool tl = active[i];
                bool tr = x + 1 < w && active[i + 1];
                bool bl = y + 1 < h && active[i + w];
                bool br = x + 1 < w && y + 1 < h && active[i + w + 1];
                uint n = uint(tl) + uint(tr) + uint(bl) + uint(br);
                if (!n) return;
                uint bw = (w + 1) / 2;
                uint t = (z * ((h + 1) / 2) + by) * bw + bx;
                atomic_store_explicit(pop + t, n, memory_order_relaxed);

                // Only inspect earlier tiles in raster order. A shared upper
                // neighbor already connects the corresponding corner or left edge.
                bool u0 = y && active[i - w];
                bool u1 = y && x + 1 < w && active[i - w + 1];
                if ((tl || tr) && (u0 || u1)) sam3_join(links, t, t - bw);
                if (tl && x && y && !u0 && active[i - w - 1]) sam3_join(links, t, t - bw - 1);
                if (tr && y && x + 2 < w && !u1 && active[i - w + 2]) sam3_join(links, t, t - bw + 1);
                if (x && (tl || bl)) {
                    bool l0 = active[i - 1], l1 = y + 1 < h && active[i + w - 1];
                    if ((l0 || l1) && !(l0 && u0 && (tl || tr))) sam3_join(links, t, t - 1);
                }
            """,
        ),
    )


@lru_cache(maxsize=1)
def _walk_links() -> MetalKernel:
    """Shorten the chains in parallel, then follow them to their exact roots."""
    return cast(
        MetalKernel,
        mx.fast.metal_kernel(
            name="sam3_tile_roots",
            input_names=["links"],
            output_names=["out"],
            source="""
                uint i = thread_position_in_grid.x;
                uint p = i;
                if (STEPS > 0) {
                    for (int k = 0; k < STEPS; ++k) {
                        uint edge = links[p];
                        if (!edge) break;
                        p = ~edge;
                    }
                    out[i] = p == i ? 0u : ~p;
                } else {
                    while (links[p] != 0) p = ~links[p];
                    out[i] = p;
                }
            """,
        ),
    )


def small_components(active: mx.array, max_area: int) -> mx.array:
    """Select active pixels in regions of at most ``max_area`` pixels per plane.

    Coordinates use the final two axes. Links and component counts use
    unsigned 32-bit integers. No edges cross masks or image boundaries.
    """
    if active.dtype != mx.bool_ or active.ndim < 2:
        raise ValueError("Area filtering requires Boolean masks with spatial dimensions.")
    if not active.size:
        return active
    if active.size >= 2**31:
        raise ValueError("Area filtering requires fewer than 2**31 pixels per batch.")
    height, width = active.shape[-2:]
    planes = mx.reshape(active, (-1, height, width))
    rows, cols = (height + 1) // 2, (width + 1) // 2
    size = planes.shape[0] * rows * cols
    links, population = _join_tiles()(
        inputs=[planes], output_shapes=[(size,), (size,)],
        output_dtypes=[mx.uint32, mx.uint32], init_value=0,
        grid=(cols, rows, planes.shape[0]), threadgroup=(min(32, cols), min(8, rows), 1),
    )
    # The shortcut length affects latency only. The final pass always reaches a root.
    for steps in (8, 0):
        links = _walk_links()(
            inputs=[links], output_shapes=[(size,)], output_dtypes=[mx.uint32],
            template=[("STEPS", steps)], grid=(size, 1, 1), threadgroup=(256, 1, 1),
        )[0]
    # The stub for indexed addition also accepts an untyped NumPy array.
    indexed = mx.zeros((size,), dtype=mx.uint32).at[links]
    add: Callable[[mx.array], mx.array] = getattr(indexed, "add")
    counts = add(population)
    tiles = mx.reshape(counts[links] <= max_area, (-1, rows, cols))
    selected = mx.repeat(mx.repeat(tiles, 2, axis=1), 2, axis=2)
    return active & mx.reshape(selected[:, :height, :width], active.shape)
