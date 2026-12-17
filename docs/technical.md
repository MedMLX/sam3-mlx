# Technical notes

These notes cover what the `precision` setting, the caches and the staged
evaluation change in speed, memory and accuracy. They are for users choosing
settings and maintainers interpreting the measurements. The
[README](../README.md) covers usage.

## Summary

- `precision="tf32"` (M5 or later) runs one image with one prompt in 243 ms
  against 513 ms in FP32. `"bf16"` takes 394 ms and has the lowest peak
  memory (2.9 GB).
- `load_model()` cuts a repeated request from 679 to 53 ms.
- The default 24-grid frame cache cuts a second video sweep from 25.3 to
  15.4 s for 0.2 GB more peak memory.

## Measurement setup

| Section | Mac | MLX | Method |
| :--- | :--- | ---: | :--- |
| Precision, repeated requests, video cache, postprocessing, stage timing | M5 Max, 40-core GPU, 128 GB | 0.32.5 | Warm medians in fresh processes, 6 counted rounds alternating the variants; ratios against the baseline with 97% intervals |
| Frame-cache eviction | M1 Max, 32-core GPU, 64 GB, macOS 27.2.1 | 0.32.4 | 6 counted rounds, 4 variants interleaved |

All runs use the pinned `mlx-community/sam3-image` weights at the default
1008-pixel resolution. Single-image measurements use the chest X-ray fixture.
Video measurements use 24 consecutive 512 × 512 axial slices (indices 57–80)
from the HCC-TACE-Seg HCC_063 CT, clipped to −160 to 240 HU and scaled to 8-bit
RGB. Peak MLX memory includes the weights.

## Precision: speed and memory

`"tf32"` runs one image with one prompt in about half the FP32 time. Another
prompt on the same image costs under 50 ms at every setting.

| Step | `"fp32"` (default) | `"tf32"` | `"bf16"` |
| :--- | ---: | ---: | ---: |
| One image with one text prompt (`set_image` + `set_text_prompt`) | 513 ms | 243 ms (×0.46-0.49) | 394 ms (×0.74-0.82) |
| Another text prompt on the same image | 46 ms | 39 ms (×0.81-0.87) | 40 ms (×0.85-0.95) |

- **Footprint:** the process footprint for one image was within 1% across the
  three settings. A further BF16 prompt added 590 MB more than an FP32 one.
- **Peak MLX memory:** 4.4 GB for one image in FP32 through `medmlx run`.
- **Image size:** the network used the same peak memory for a 450×280 CT slice
  and a 2560×2930 radiograph.
- **Large stacks:** each Boolean mask occupies height × width bytes on the
  original grid. The file runner writes large stacks in query order in groups
  sized for 64 MiB of FP32 values, with at least one mask per group.
  `Sam3Processor.predict` returns the entire stack. To consume one group at a
  time, iterate over each result's `masks` from `predict_filtered`.

### Accuracy by precision

All three settings find the same detections as upstream. `"tf32"` applies to
every MLX computation in the process, because MLX reads `MLX_ENABLE_TF32` at the
first float32 product and keeps it. A build whose `precision` disagrees with
the process setting raises an error.

The table gives the largest absolute difference per image from upstream
PyTorch SAM 3 (FP32, CPU) on the six medical fixtures in
`tests/fixtures/upstream_text_prompts.json` (relative for mask area).
Upstream's own examples run the model under BF16 autocast.

| Fixture | Detections | `"fp32"` score / box / mask area | `"tf32"` | `"bf16"` |
| :--- | ---: | :--- | :--- | :--- |
| Chest X-ray | 2 | 6e-6 / 0.0005 px / 0% | 0.0002 / 0.05 px / 0.03% | 0.0067 / 0.15 px / 0.04% |
| Dermoscopy | 1 | 2e-6 / 0.0006 px / 0% | 0.0008 / 0.07 px / 0.03% | 0.0028 / 0.25 px / 0.01% |
| Microscopy | 4 | 4e-5 / 0.002 px / 0.005% | 0.0046 / 0.36 px / 0.24% | 0.012 / 0.48 px / 0.69% |
| CT, MRI, ultrasound | 0 | — | — | — |

## Repeated requests

With `load_model()`, the runner reuses the weights across images and the last
encoding when the resolution and decoded RGB pixels match.

| Case (FP32, six paired rounds) | Without reuse | With reuse | 97% time ratio interval |
| :--- | ---: | ---: | :--- |
| Repeated `"lungs"` request, chest X-ray | 679 ms | 53 ms | 0.076–0.086 |
| Three different images in sequence (median) | 2.23 s | 1.92 s | 0.811–0.869 |

The first request took about one second either way. Both tests included
reading the input, writing the results and reading them back.

The interactive runner validates both checkpoints and retains only the vision
trunk, three pyramid levels and interactive predictor. A single click on the
same image used 2.72 GB of peak MLX memory. The model scores all three
candidates before resizing the highest-scoring mask. A correction reuses its
logits at 288 × 288, clipped to [−32, 32].

## Video frame cache

The default predictor caches the vision transformer's output for 24 frames and
rebuilds the feature pyramid on each visit. A second sweep over the same clip
then skips every transformer pass, for about 0.2 GB more peak memory than the
four-frame cache.

A 72 × 72 × 1024 grid takes 20.25 MiB, or 486 MiB for 24 frames. The predictor
keeps full pyramids if the clip length or `frame_feature_cache_size` is four or
less. On a miss, it favors frames needed next in the current direction.
Closing the session frees its cache.

The first sweep prompts frame 10 with `"liver"` and tracks both directions. The
second prompts frame 0 and tracks forward. Times run from session open through
close.

| Cache | One sweep | Two sweeps | Peak MLX memory, two sweeps |
| :--- | ---: | ---: | ---: |
| 4 pyramids | 13.429 s | 25.275 s | 4.73 GB |
| 20 grids | 13.387 s | 17.417 s | 4.82 GB |
| 24 grids (default) | 13.425 s | 15.421 s | 4.91 GB |

With 24 grids, the second sweep skipped all 20 transformer passes that the
four-frame cache required. The 97% time ratio interval was 0.607–0.617 for two
sweeps and 0.995–1.006 for one. Frame order, masks, boxes, scores and track IDs
matched bit for bit in both tests and in a six-slice replay with a box followed
by point prompts.

### Eviction timing

Evicting a frame before encoding the next one lowers the peak by 111.5 MB
(1.86%) at four frames, in all six pairs. Wall time is unchanged. Each worker
loaded the model, then timed two fresh sessions from open through close. The
table gives medians for the first and second session and the maximum peak
across both. These peaks predate [staged evaluation](#staged-evaluation), which
lowers each by about 1.1 GB.

| Frame cache entries | Eviction | Peak MLX memory | First session | Warm session |
| ---: | :--- | ---: | ---: | ---: |
| 1 | After encoding | 5.648 GB | 22.207 s | 21.964 s |
| 2 | After encoding | 5.759 GB | 22.207 s | 21.972 s |
| 4 | After encoding | 5.982 GB | 22.207 s | 21.967 s |
| 4 | Before encoding | 5.871 GB | 22.203 s | 21.971 s |

The 97% paired wall-time ratio intervals were 0.9994–1.0049 for the first
session and 0.9999–1.0006 for the warm session. Each capacity encoded 24 frames
on the first sweep. Re-prompting at frame 0 and sweeping again in the same
session took 23, 22 and 20 encodes with capacities 1, 2 and 4. At capacity 4,
early eviction preserved the encoding counts, all 85 propagated masks bit for
bit, and the track IDs across both sweeps.

## Mask postprocessing

Both postprocessing steps run on Metal.

- **Hole filling:** the interactive predictor fills eight-connected background
  regions of at most 256 pixels on the model grid, including regions at the
  border. Each 2 × 2 tile needs only one component ID because all active pixels
  in a tile touch. Neighboring tiles join only where their active pixels touch.
  For one selected chest X-ray mask, filling took 0.49 ms, down from 0.95 ms
  with host labeling (six paired rounds, 97% time ratio interval 0.475–0.552).
- **Resize and threshold:** the binary resize kernel interpolates vertically and
  then horizontally in FP32. Interactive masks use a positive logit. Grounding
  uses a sigmoid score strictly above 0.5, so small positive logits that round
  to 0.5 remain background. On a 2207 × 1929 image, resizing and thresholding
  three masks took 0.76 ms and 19 MiB of peak MLX memory, down from 2.38 ms and
  237 MiB.

## Staged evaluation

Staged evaluation lowers peak MLX memory by 0.4 to 1.1 GB without changing
results or speed.

Without `compile=True`, the image path evaluates each trunk block and each
pyramid head before building the next. The grounding path does the same for each
fusion-encoder layer, the decoder output and each level of the mask head's pixel
decoder. The operations are unchanged. Raw predictions, masks and the prediction
record were bit-identical for text, box and point prompts in all three precision
settings, and so were the 192 output arrays of two tracked sessions. The
compiled paths are unchanged. The video row below used the earlier four-frame
cache.

| Workload | Before | After |
| :--- | ---: | ---: |
| One image, `"fp32"` | 5.419 GB | 4.388 GB |
| One image, `"tf32"` | 5.192 GB | 4.388 GB |
| One image, `"bf16"` | 3.272 GB | 2.905 GB |
| Tracked video, `"fp32"`, 24 or 96 frames | 5.871 GB | 4.730 GB |

In FP32, a warm `set_image` took 432 ms before and 441 ms after, and one
fresh-process `run` of an image 0.74 s before and 0.79 s after. The tracked
session's wall time did not change beyond run-to-run drift.

## Where the time goes

The ViT trunk (32 blocks, width 1024, 72×72 tokens) is about 90% of an image,
and its matrix multiplies dominate.

| Operation, per image, full FP32 | Time |
| :--- | ---: |
| MLP projections | about 230 ms |
| Attention input projection | 74 ms |
| Attention output projection | 25 ms |
| Attention (28 windowed and 4 global blocks) | about 22 ms |
| RoPE, layer norms and patch embedding | under 10 ms together |

### TF32 and the matrix multiplies

In MLX 0.32.5, float32 matrix multiplies use the M5 neural-accelerator kernels
only when TF32 is enabled. `medmlx-core` sets an unset `MLX_ENABLE_TF32` to `0`
so results match the FP32 upstream reference. With `"fp32"`, the projections
therefore run on the regular GPU kernels at 11-15 TFLOP/s. `"tf32"` sets the
variable to `1`, and the projections then run about three times faster while
attention is unchanged. For the MLP's first projection (5184 × 1024 by
1024 × 4736), one product takes 3.3 ms in FP32, 1.0 ms in TF32 and 0.8 ms in
BF16.

### Fusion-encoder attention

The fusion encoder's attention heads are 32 wide, below the 64-wide minimum of
MLX's fused attention kernel. Without a mask, `attention_metal.py` runs them on
an FP32 flash-attention Metal kernel at their real width. Each 5184-token
self-attention takes 2.4 ms instead of 4.8 ms when zero-padded to 64.

- **Speed and memory:** a further text prompt on the same image takes 27% less
  time (paired fresh-process rounds, 97% ratio interval 0.68-0.87) and its peak
  process footprint is 230 MB lower.
- **Accuracy:** against the padded path, masks on the six medical fixtures are
  identical, scores differ by at most 1.2e-7 and boxes by 6e-5 px.
- **Masked heads:** these are still zero-padded to 64 for queries longer than 8
  tokens. This keeps the result and avoids MLX's unfused path, which
  materializes the full score matrix. Padding lowered peak memory from 8.6 to
  5.7 GB for one image.
