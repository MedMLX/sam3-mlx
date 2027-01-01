<div align="center">

# SAM 3

Segment objects in images or video frames with text, boxes or points.

[![PyPI](https://img.shields.io/pypi/v/sam3-mlx)](https://pypi.org/project/sam3-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/sam3-mlx)](https://pypi.org/project/sam3-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/sam3-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-SAM-blue)](https://github.com/MedMLX/sam3-mlx/blob/v0.5.2/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/mlx-community/sam3-image)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/sam3-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/sam3-mlx/main/docs/showcase.png" alt="An abdominal CT slice, the SAM 3 mask for the text prompt liver, and the AMOS22 reference liver label" width="100%"></a>

<sub>Abdominal CT, SAM 3 prediction for “liver” and reference mask from [AMOS22](https://zenodo.org/records/7262581) (Ji et al., CC BY 4.0).</sub>

[Model guide](https://medmlx.org/models/sam3-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/mlx-community/sam3-image) · [Original model](https://github.com/facebookresearch/sam3)

</div>

| Input | Output |
| :--- | :--- |
| One 2D image, or one frame of an image folder or video · text, box or point prompt | Masks, pixel boxes and scores at the input resolution |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `sam3` | 3.4 GB | 4.4 GB | M5 Max, one image at the default 1008-pixel resolution |
| `sam3`, interactive runner | 3.4 GB + 17 MB | 2.7 GB | M5 Max, one foreground click on a radiograph at 1008 pixels |
| `sam3`, tracked video | 3.4 GB | 4.9 GB | M5 Max, two sweeps of a 24-frame CT series at 1008 pixels |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv venv --python 3.13
source .venv/bin/activate
uv pip install "sam3-mlx>=0.5.2"
```

## Run

Download the example image.

```sh
curl -LO https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png
```

```python
from sam3_mlx import run

result = run(image_path="astronaut.png", prompt="helmet", output_dir="out")
print(result["outputs"]["mask"])
```

The first run downloads [`mlx-community/sam3-image`](https://huggingface.co/mlx-community/sam3-image)
(3.4 GB). Use `medmlx setup sam3` to download the base model ahead of time.

### Inputs and outputs

Grounding finds objects that match the supplied prompts. Interactive mode
selects one object with a tight box or a foreground click. You can include
foreground and background clicks in the same request.

| Argument | Meaning |
| --- | --- |
| `image_path` or `video_path` | One 2D image Pillow can read, or an image folder or video with `frame_index` |
| `output_dir` | Directory for the result files |
| `overwrite` | Set to `True` to replace the requested files. Other files stay in place |
| `save_union_mask` | Set to `True` to also save one PNG for all detections |
| `mode` | `"grounding"` (default) or `"interactive"` |
| `prompt` | Text such as `"helmet"` for grounding. SAM 3 truncates prompts longer than 32 tokens, including the start and end tokens; the unreleased development version also warns |
| `box_cxcywh_normalized` | `[center_x, center_y, width, height]` in [0, 1] with positive width and height |
| `box_label` | `True` for a foreground box. Grounding also accepts `False` |
| `point_xy_normalized` | One `[x, y]` pair or a list of pairs in [0, 1], relative to image width and height |
| `point_label` | `True` for foreground or `False` for background. Supply one value for all clicks or one per click |
| `confidence_threshold` | Keep scores strictly above this value (default 0.5) |
| `resolution` | 1008 by default. Grounding accepts other positive multiples of 14 |
| `frame_index` | Zero-based index for a folder or video (default 0) |
| `weights_path` | Optional folder containing the base `model.safetensors` |
| `interactive_weights_path` | Optional folder containing the interactive head's `model.safetensors` |
| `precision` | `"fp32"` (default), `"tf32"` or `"bf16"`. See [Precision](#precision) |

| Output | File | Contents |
| --- | --- | --- |
| `mask` | `masks.npy` | Boolean `(N, height, width)`, one mask per detection, at the input image or frame resolution |
| `union_mask` | `union_mask.png` | Optional grayscale mask. Pixels inside any detection are white (255). All others are black (0) |
| `detections` | `prediction.json` | Pixel boxes `[x0, y0, x1, y1]`, scores, frame-local `object_ids` (video only, otherwise `null`) and the request settings |

- **Images** must be 8-bit and single-frame. The unreleased development version
  rejects multi-frame files and applies the EXIF display orientation to
  coordinates and masks; 0.5.2 does neither. Window high-depth images before
  exporting a slice from DICOM, NIfTI or a 3D volume to PNG.
- **Video folders** use numeric or natural order (`slice_2` before `slice_10`).
  Video files require `uv pip install "sam3-mlx[video]>=0.5.2"`.
- **Results** include paths in `outputs`, pixel coordinate metadata in
  `artifacts` and the contents of `prediction.json` in `details`. With no
  detections the mask shape is `(0, height, width)` and the optional PNG is black.
- **Interactive scores** estimate mask IoU. For a single click, the runner
  selects the highest of three scores. It returns at most one nonempty mask
  and its tight box with exclusive right and bottom edges.

### Repeated prompts and corrections

`load_model` keeps the weights and the last image's features across calls.
Choose `mode="grounding"` (default) or `mode="interactive"` when loading.
Each `model.run` starts a new selection. In interactive mode, `model.refine`
adds clicks to the last selection using `point_xy_normalized` and
`point_label` (default `True`). Give the refinement its own `output_dir`.

```python
from sam3_mlx import load_model

with load_model(mode="interactive") as model:
    first = model.run(image_path="astronaut.png", output_dir="first",
                      point_xy_normalized=[0.51, 0.16], save_union_mask=True)
    refined = model.refine(output_dir="refined", point_xy_normalized=[0.75, 0.70],
                           point_label=False)
    print(refined["outputs"]["union_mask"])
```

`refine` keeps the box, clicks, threshold and PNG setting. It uses the previous mask's
logits when that mask was nonempty. The runner rereads the file and rejects
edits if the pixels changed. Images over 64 MiB in RGB bypass caching and
require a complete prompt with each `run`. Leaving the `with` block releases
the model and cached features.

### Precision

| `precision` | What runs | Largest difference from upstream SAM 3 (FP32) on the six medical fixtures |
| :--- | :--- | :--- |
| `"fp32"` (default) | Full float32 | Score 4e-5, box 0.002 px, 2 mask pixels |
| `"tf32"` | Float32 model; matrix products on the GPU's neural accelerators. M5 or later | Score 0.005, box 0.4 px, 0.24% of mask area |
| `"bf16"` | BF16 projections in the backbone and detector; FP32 mask head | Score 0.012, box 0.5 px, 0.7% of mask area |

Every level finds the same detections as upstream on those fixtures. Speed for
each level is in the
[technical notes](https://github.com/MedMLX/sam3-mlx/blob/main/docs/technical.md).

- `"tf32"` applies to every MLX model in the Python process, so build the model
  before other MLX work, or start Python with `MLX_ENABLE_TF32=1`.
- MLX fixes its float32 product precision for the whole process at its first
  float32 product. A `"fp32"` or `"bf16"` model in a process already running
  TF32, or a `"tf32"` model in one fixed to full FP32 or on a chip before M5,
  stops with an error; start a new Python process.

### Python API

Use `Sam3Processor` to work with MLX arrays in memory.

```python
from sam3_mlx import build_sam3_image_model
from sam3_mlx.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model()
processor = Sam3Processor(model, resolution=1008)

state = processor.set_image("astronaut.png")
state = processor.set_text_prompt("helmet", state)
masks, boxes, scores = state["masks"], state["boxes"], state["scores"]
```

`masks` is boolean `(N, 1, height, width)`, `boxes` are pixel `[x0, y0, x1, y1]`
and `scores` has shape `(N,)`. `build_sam3_image_model` and
`build_sam3_predictor` take the same `precision` values as `run`;
`compile=True` compiles the image graph with MLX, which can change outputs
slightly.

**Soft masks for image editors**

Defer prediction until `predict_filtered` so the detector runs once. Each block holds FP32
probabilities in detection order, with shape `(N, 1, height, width)`.
An empty result yields no blocks.

```python
import mlx.core as mx
from sam3_mlx import Sam3Processor, build_sam3_image_model

processor = Sam3Processor(
    build_sam3_image_model(), mask_batch_bytes=64 * 1024**2
)
state = processor.set_image("astronaut.png")
processor.set_text_prompt("helmet", state, run_grounding=False)
detections = processor.predict_filtered(state)[0]
for masks in detections.masks.iter_probabilities():
    mx.eval(masks)
    print(masks.shape)
    del masks
```

Use `masks > 0.5` inside the loop for binary masks. Set `mask_batch_bytes`
on `Sam3Processor` to group masks by output size (64 MiB by default).
Peak memory can be higher, and a single mask can exceed the target.
Call `processor.reset_all_prompts(state)` before an independent prompt.
It clears text, points, boxes and results while keeping the image encoding
and the text cache.

**Interactive prompts**

The interactive head downloads on first use (17 MB from
[MedMLX/sam3-interactive](https://huggingface.co/MedMLX/sam3-interactive)).
Use `predict_inst` for pixel coordinates and access to all candidates.

```python
import numpy as np
from sam3_mlx import build_sam3_image_model
from sam3_mlx.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model(enable_inst_interactivity=True)
state = Sam3Processor(model).set_image("astronaut.png")
masks, scores, _ = model.predict_inst(
    state, point_coords=np.array([[260, 80]]), point_labels=np.array([1])
)
```

`masks` holds three candidates `(3, height, width)`. For one mask, set
`multimask_output=False`. A pixel box uses `box=np.array([x0, y0, x1, y1])`.

For video, `build_sam3_predictor()` opens sessions over image folders, lists
of Pillow images or video files. `track=True` links detections across frames.

```python
from sam3_mlx import build_sam3_predictor

predictor = build_sam3_predictor()
session = predictor.start_session("frames/", track=True)["session_id"]
try:
    predictor.add_prompt(session, frame_idx=0, text="kidney")
    for frame in predictor.propagate_in_video(session, propagation_direction="forward"):
        ids = frame["outputs"]["out_obj_ids"]
finally:
    predictor.close_session(session)
```

ByteTrack associates boxes by overlap and motion. An object keeps its ID
through 30 missed frames and appears only where the prompt detects it. The
first frame gets IDs immediately. Later arrivals need three more detections.
With the default threshold of 0.5, a score as low as 0.1 can continue
an active track. Starting or recovering a track requires at least 0.5.

`build_sam3_predictor` accepts the following cache limits.

| Option | Default per session |
| :--- | :--- |
| `frame_feature_cache_size` | 24 frames for the default FP32 detector. Compiled models, interactive models, other precisions and custom processors keep four full encodings |
| `frame_feature_cache_bytes` | 1 GiB. Larger encodings run uncached |

### Weights

Weights are cached in `~/.cache/medmlx/sam3` (set `MEDMLX_ASSET_CACHE` to move
it), and later runs work offline. To pin a revision:

```sh
hf download mlx-community/sam3-image model.safetensors --revision b72a14d8127e17e6f2a3d2e075bbbf4307ba146e --local-dir sam3-weights
```

Only these converted MLX weights load; Meta's PyTorch `.pt` checkpoints do not. Meta's
original checkpoints on Hugging Face require an access request; this converted copy
does not.

Weight terms are the [SAM License](https://github.com/MedMLX/sam3-mlx/blob/v0.5.2/LICENSE):

- royalty-free, including commercial use;
- not for military, weapons or other uses barred by trade controls;
- publications must acknowledge SAM.

### Limits

- SAM 3 is a general-purpose model; its accuracy on medical images is not
  established.
- Requires macOS 14 or later.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `sam3` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor sam3
medmlx describe sam3
```

Use the sample image above. Match masks in `outputs/cli-helmet/masks.npy` to the detections in `outputs/cli-helmet/prediction.json`.

```sh
medmlx run sam3 image_path=astronaut.png prompt=helmet output_dir=outputs/cli-helmet
```

## License

Code: [SAM License](https://github.com/MedMLX/sam3-mlx/blob/v0.5.2/LICENSE), with
MIT-licensed tokenizer code from OpenAI CLIP and open_clip.
Weights: SAM License. See [third-party notices](https://github.com/MedMLX/sam3-mlx/blob/v0.5.2/THIRD_PARTY_NOTICES.md).
Not affiliated with Meta.
