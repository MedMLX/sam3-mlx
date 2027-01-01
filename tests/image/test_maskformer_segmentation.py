from __future__ import annotations

import importlib

import mlx.core as mx
import numpy as np

from sam3_mlx.mlx_runtime import to_numpy
from sam3_mlx.model.maskformer_segmentation import (
    PixelDecoder,
    UniversalSegmentationHead,
)
from sam3_mlx.model.model_misc import MultiheadAttention
from sam3_mlx.precision import apply_precision_policy

torch = importlib.import_module("torch")


def test_pixel_decoder_matches_torch_group_norm_semantics() -> None:
    torch_conv = torch.nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1)
    torch_norm = torch.nn.GroupNorm(8, 8)
    decoder = PixelDecoder(hidden_dim=8, num_upsampling_stages=1)

    with torch.no_grad():
        torch_conv.weight.copy_(
            torch.linspace(-0.2, 0.2, steps=torch_conv.weight.numel()).reshape_as(
                torch_conv.weight
            )
        )
        torch_conv.bias.copy_(torch.linspace(-0.05, 0.05, steps=8))
        torch_norm.weight.copy_(torch.linspace(0.8, 1.2, steps=8))
        torch_norm.bias.copy_(torch.linspace(-0.1, 0.1, steps=8))

    decoder.conv_layers[0].weight = mx.array(
        torch_conv.weight.detach().numpy().transpose(0, 2, 3, 1)
    )
    decoder.conv_layers[0].bias = mx.array(torch_conv.bias.detach().numpy())
    decoder.norms[0].weight = mx.array(torch_norm.weight.detach().numpy())
    decoder.norms[0].bias = mx.array(torch_norm.bias.detach().numpy())

    high_res = np.linspace(-1.5, 1.5, num=1 * 8 * 4 * 4, dtype=np.float32).reshape(
        1, 8, 4, 4
    )
    low_res = np.linspace(0.75, -0.75, num=1 * 8 * 2 * 2, dtype=np.float32).reshape(
        1, 8, 2, 2
    )

    with torch.no_grad():
        expected = (
            high_res
            + torch.nn.functional.interpolate(
                torch.from_numpy(low_res),
                size=high_res.shape[-2:],
                mode="nearest",
            ).numpy()
        )
        expected = torch_conv(torch.from_numpy(expected))
        expected = torch.nn.functional.relu(torch_norm(expected)).numpy()

    # The decoder runs NHWC.
    actual = decoder(
        [mx.array(high_res.transpose(0, 2, 3, 1)), mx.array(low_res.transpose(0, 2, 3, 1))]
    )

    np.testing.assert_allclose(
        to_numpy(actual), expected.transpose(0, 2, 3, 1), rtol=1e-5, atol=1e-5
    )


def test_universal_segmentation_head_preserves_bf16_mask_logits_and_layout() -> None:
    """Keep the FP32 mask boundary under bf16; masks are ``(B, Q, H, W)`` and ``(B, 1, H, W)``."""
    mx.random.seed(0)
    hidden_dim = 8
    hi_h, hi_w = 6, 10
    lo_h, lo_w = 3, 5

    head = UniversalSegmentationHead(
        hidden_dim=hidden_dim,
        pixel_decoder=PixelDecoder(hidden_dim=hidden_dim, num_upsampling_stages=1),
        cross_attend_prompt=MultiheadAttention(hidden_dim, 2),
    )
    backbone_feats = [
        mx.reshape(mx.linspace(-1, 1, hidden_dim * hi_h * hi_w), (1, hidden_dim, hi_h, hi_w)),
        # Replaced by encoder_hidden_states below; only its shape matters.
        mx.zeros((1, hidden_dim, lo_h, lo_w)),
    ]

    def run() -> dict[str, mx.array]:
        return head(
            backbone_feats=backbone_feats,
            obj_queries=mx.reshape(
                mx.linspace(-1, 1, 3 * hidden_dim), (1, 1, 3, hidden_dim)
            ),
            image_ids=mx.array([0]),
            encoder_hidden_states=mx.reshape(
                mx.linspace(-0.5, 0.5, lo_h * lo_w * hidden_dim),
                (1, lo_h * lo_w, hidden_dim),
            ),
            prompt=mx.reshape(mx.linspace(0.5, -0.5, 2 * hidden_dim), (2, 1, hidden_dim)),
            prompt_mask=mx.array([[False, True]]),
        )

    reference = run()
    apply_precision_policy(head, "bf16")
    output = run()

    assert output["pred_masks"].shape == (1, 3, hi_h, hi_w)
    assert output["semantic_seg"].shape == (1, 1, hi_h, hi_w)
    for key in ("pred_masks", "semantic_seg"):
        np.testing.assert_allclose(
            to_numpy(output[key].astype(mx.float32)),
            to_numpy(reference[key]),
            rtol=1e-6,
            atol=1e-6,
            err_msg=key,
        )
