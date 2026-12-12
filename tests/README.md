# Test suite layout

Tests are grouped by the contract they protect:

- `api/`: public exports, builders and video predictor sessions.
- `checkpoint/`: checkpoint key mapping, tensor layout, loading and the pinned
  parameter tree.
- `image/`: the image processor, mask head, ROI Align, resize preprocessing, the
  interactive predictor, the medical fixtures and, when the weights are cached,
  the real checkpoint against recorded upstream SAM 3 detections.
- `medmlx/`: file requests, model reuse, interactive corrections and output files.
- `perflib/`: connected-component labeling and eight-connected mask filtering on Metal.
- `proofs/`: Z3 SMT2 invariant proofs and runner.
- `runtime/`: attention, encoder, decoder, geometry, position encoding, caches,
  precision and other MLX building blocks.
- `video/`: video frame loading, per-frame inference and box tracking.

Fixture paths live in `tests/_paths.py`.
