# Formal and Property-Based Invariants

This repository verifies runtime invariants across its hot kernels,
preprocessing boundary, cache policy, and detector post-processing using both
SMT2 proofs (`z3 -T:15`) and Hypothesis property tests.

## Z3 SMT2 Proofs (`tests/proofs/`)

Run all proofs via `pytest tests/proofs/test_proofs.py` or individually with
`z3 -T:15 -smt2 <proof.smt2>`.

| Proof | Logic | Verified Invariant |
| --- | --- | --- |
| `roi_align_bounds.smt2` | `QF_LIA` | Clamped bilinear neighbor indices satisfy `0 <= low <= high <= size - 1` and `high <= low + 1` for all `size >= 1`; inverted and degenerate box extents clamp to `>= 1`; factored SAM 3 tensor offsets stay inside `[0, N*C*H*W)` and `[0, K*C*PH*PW)`. |
| `resize_weights.smt2` | `QF_LRA` | For any `in_size >= 1`, `0 < center < in_size`, `support >= 1.0`, and `0 < invscale <= 1.0`, the nearest source pixel falls inside `[start, stop)` with unnormalized weight `>= 0.5`, guaranteeing `total >= 0.5 > 0` and normalized weights in `[0, 1]`. |
| `bounded_cache.smt2` | `QF_LIA` | For `maxsize >= 1`, `BoundedLRUCache` preserves `0 <= size <= maxsize` across `get`, `set`, `reserve` + `set`, and `clear`, and `reserve()` leaves `0 <= size < maxsize`. |
| `component_union.smt2` | `QF_BV` | Each atomic update links a tile to a strictly smaller index. The replacement edge and any pending join preserve connectivity, as does skipping neighbors already connected through the tile above. |

## Hypothesis Properties

- **ROI Align inverted and arbitrary boxes** (`tests/image/test_roi_align.py`):
  arbitrary, degenerate, and inverted (`x2 < x1` or `y2 < y1`) boxes produce
  finite outputs matching `torchvision.ops.roi_align`.
- **Separable resize weight normalization** (`tests/image/test_resize_preprocessing_parity.py`):
  every output row of `_resize_weights_1d(in_size, out_size)` has in-range
  indices, non-negative finite weights, and a strictly positive sum near `1.0`.
- **Unit-float to uint8 conversion** (`tests/image/test_sam3_image_processor.py`):
  `_numpy_to_uint8` on arbitrary `[0.0, 1.0]` `float32`/`float64` arrays matches
  `torchvision.transforms.v2.ToDtype(torch.uint8, scale=True)` pixel-for-pixel
  without `256 -> 0` wraparound.
- **Non-finite prediction rejection** (`tests/image/test_sam3_image_processor.py`):
  any `NaN` or `+/-inf` element in any `RawPrediction` field causes
  `Sam3Processor.predict` to raise `ValueError` before score or mask thresholding.
- **Bounded LRU capacity and eviction** (`tests/runtime/test_bounded_cache.py`):
  arbitrary `set`, `get`, `reserve` + `set`, and `clear` sequences never exceed
  `maxsize` and match an `OrderedDict` LRU reference.
