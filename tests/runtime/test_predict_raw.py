from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest
from mlx import nn

from sam3_mlx.mlx_runtime import evaluate_boundary, to_numpy
from sam3_mlx.model.data_misc import FindStage
from sam3_mlx.model.decoder import TransformerDecoder, TransformerDecoderLayer
from sam3_mlx.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
from sam3_mlx.model.geometry_encoders import Prompt, SequenceGeometryEncoder
from sam3_mlx.model.io_utils import DEFAULT_LAZY_FRAME_CACHE_SIZE
from sam3_mlx.model.maskformer_segmentation import (
    PixelDecoder,
    UniversalSegmentationHead,
)
from sam3_mlx.model.model_misc import (
    DotProductScoring,
    MultiheadAttention,
    TransformerWrapper,
)
from sam3_mlx.model.necks import Sam3DualViTDetNeck
from sam3_mlx.model.position_encoding import PositionEmbeddingSine
from sam3_mlx.model.sam3_image import Sam3Image
from sam3_mlx.model.text_encoder_ve import VETextEncoder
from sam3_mlx.model.tokenizer_ve import SimpleTokenizer
from sam3_mlx.model.vitdet import ViT
from sam3_mlx.model.vl_combiner import SAM3VLBackbone
from sam3_mlx.model_builder import build_sam3_predictor, default_bpe_path
from sam3_mlx.precision import apply_precision_policy
from tests._images import chest_frame


class _Clearable(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.cleared: list[str] = []

    def clear_compiled_visual(self) -> None:
        self.cleared.append("visual")

    def clear_compiled_grounding(self) -> None:
        self.cleared.append("grounding")


def test_apply_precision_policy_clears_compiled_visual_and_grounding() -> None:
    model = _Clearable()
    apply_precision_policy(model, "bf16")
    assert model.cleared == ["visual", "grounding"]


def _tiny_grounding_model() -> Sam3Image:
    mx.random.seed(19)

    def encoder_layer() -> TransformerEncoderLayer:
        return TransformerEncoderLayer(
            d_model=8,
            dim_feedforward=16,
            pos_enc_at_attn=True,
            pos_enc_at_cross_attn_keys=False,
            self_attention=MultiheadAttention(8, 2),
            cross_attention=MultiheadAttention(8, 2),
        )

    def geometry_layer() -> TransformerEncoderLayer:
        return TransformerEncoderLayer(
            d_model=8,
            dim_feedforward=16,
            pos_enc_at_attn=False,
            pos_enc_at_cross_attn_keys=True,
            self_attention=MultiheadAttention(8, 2),
            cross_attention=MultiheadAttention(8, 2),
        )

    def decoder_layer() -> TransformerDecoderLayer:
        return TransformerDecoderLayer(
            d_model=8,
            dim_feedforward=16,
            cross_attention=MultiheadAttention(8, 2),
            n_heads=2,
        )

    encoder = TransformerEncoderFusion(layer=encoder_layer, num_layers=1)
    decoder = TransformerDecoder(
        layer=decoder_layer, num_layers=1, num_queries=2, d_model=8
    )
    geometry = SequenceGeometryEncoder(
        d_model=8,
        pos_enc=PositionEmbeddingSine(num_pos_feats=8),
        num_layers=1,
        layer=geometry_layer,
        roi_size=2,
    )
    head = UniversalSegmentationHead(
        hidden_dim=8,
        pixel_decoder=PixelDecoder(hidden_dim=8, num_upsampling_stages=1),
        cross_attend_prompt=MultiheadAttention(8, 2),
    )
    model = Sam3Image(
        # predict_raw accepts precomputed image/text features; no backbone runs.
        backbone=cast(SAM3VLBackbone, nn.Identity()),
        transformer=TransformerWrapper(encoder, decoder, d_model=8),
        input_geometry_encoder=geometry,
        segmentation_head=head,
        dot_prod_scoring=DotProductScoring(d_model=8, d_proj=8),
    )
    model.eval()
    evaluate_boundary(cast(object, model.parameters()))
    return model


@pytest.mark.parametrize("batch_size", [1, 2])
def test_compiled_predict_raw_preserves_eager_outputs(batch_size: int) -> None:
    model = _tiny_grounding_model()
    stage = FindStage(
        img_ids=mx.arange(batch_size, dtype=mx.int64),
        text_ids=mx.arange(batch_size, dtype=mx.int64),
    )
    prompt = Prompt.empty(batch_size)
    features = [
        mx.reshape(
            mx.sin(mx.arange(batch_size * 128, dtype=mx.float32)),
            (batch_size, 8, 4, 4),
        ),
        mx.reshape(
            mx.cos(mx.arange(batch_size * 32, dtype=mx.float32)),
            (batch_size, 8, 2, 2),
        ),
    ]
    previous_semantic: npt.NDArray[np.generic] | None = None
    for sign in (1.0, -1.0):
        backbone_out = {
            "backbone_fpn": [sign * feature for feature in features],
            "vision_pos_enc": [mx.zeros_like(feature) for feature in features],
            "language_features": mx.reshape(
                mx.linspace(-0.5, 0.5, batch_size * 24), (3, batch_size, 8)
            ),
            "language_mask": mx.tile(
                mx.array([[False, False, True]]), (batch_size, 1)
            ),
        }
        keys = set(backbone_out)
        model.compile_grounding = False
        expected = model.predict_raw(backbone_out, stage, prompt)
        model.compile_grounding = True
        actual = model.predict_raw(backbone_out, stage, prompt)

        assert set(backbone_out) == keys
        assert expected["pred_masks"].shape == (batch_size, 2, 4, 4)
        assert "semantic_seg" in expected
        assert set(actual) == set(expected)
        actual_arrays = cast(Mapping[str, mx.array], actual)
        for key, expected_value in cast(Mapping[str, mx.array], expected).items():
            np.testing.assert_allclose(
                to_numpy(actual_arrays[key]),
                to_numpy(expected_value),
                rtol=1e-5,
                atol=1e-6,
                err_msg=key,
            )
        assert "semantic_seg" in actual
        semantic = to_numpy(actual["semantic_seg"])
        assert semantic.shape == (batch_size, 1, 4, 4)
        if previous_semantic is not None:
            assert not np.array_equal(semantic, previous_semantic)
        previous_semantic = semantic


def _tiny_video_backbone() -> SAM3VLBackbone:
    trunk = ViT(
        img_size=28, patch_size=14, embed_dim=8, depth=1, num_heads=2,
        global_att_blocks=(0,), pretrain_img_size=28,
    )
    neck = Sam3DualViTDetNeck(
        trunk, PositionEmbeddingSine(num_pos_feats=8), d_model=8, scale_factors=(2.0, 1.0)
    )
    text = VETextEncoder(
        d_model=8, tokenizer=SimpleTokenizer(default_bpe_path()),
        width=8, heads=2, layers=1, context_length=6,
    )
    return SAM3VLBackbone(neck, text)


def test_video_session_uses_replacement_backbone() -> None:
    """A new session must encode frames with the supplied model's current weights."""
    model = _tiny_grounding_model()
    model.backbone = _tiny_video_backbone()
    model.eval()
    predictor = build_sam3_predictor(image_model=model, resolution=28, confidence_threshold=0)
    frame = chest_frame((32, 24))

    def scores(count: int) -> npt.NDArray[np.float32]:
        session = predictor.start_session([frame] * count)["session_id"]
        try:
            return predictor.add_prompt(session, 0, text="lung")["outputs"]["out_probs"]
        finally:
            predictor.close_session(session)

    original = scores(5)
    model.backbone = _tiny_video_backbone()
    model.eval()
    expected = scores(1)  # A single frame always goes through the full image processor.
    assert not np.array_equal(expected, original)
    np.testing.assert_array_equal(scores(5), expected)


@pytest.mark.parametrize(
    ("size", "spare_bytes", "bf16", "retained"),
    [
        (None, 0, False, True),
        (None, -1, False, False),
        (DEFAULT_LAZY_FRAME_CACHE_SIZE, 0, False, False),
        (None, 1 << 20, True, False),
        (DEFAULT_LAZY_FRAME_CACHE_SIZE + 1, 1 << 20, True, True),
    ],
)
def test_video_replay_after_rgb_eviction(
    tmp_path: Path, size: int | None, spare_bytes: int, bf16: bool, retained: bool,
) -> None:
    """Honor the current precision's default and explicit frame and byte limits."""
    model = _tiny_grounding_model()
    model.backbone = _tiny_video_backbone()
    model.eval()
    count = DEFAULT_LAZY_FRAME_CACHE_SIZE + 1
    for index in range(count):
        chest_frame((32, 24), offset=index * 10).save(tmp_path / f"{index}.png")
    grid_bytes = 2 * 2 * 8 * 4  # 28 pixels at stride 14, 8 FP32 channels
    predictor = build_sam3_predictor(
        image_model=model, resolution=28, confidence_threshold=0,
        frame_feature_cache_size=size,
        frame_feature_cache_bytes=count * grid_bytes + spare_bytes,
    )
    if bf16:
        apply_precision_policy(model, "bf16")
    session = predictor.start_session(tmp_path)["session_id"]
    try:
        expected = predictor.add_prompt(session, 0, text="lung")["outputs"]
        assert len(expected["out_probs"]) > 0
        list(predictor.propagate_in_video(session, "forward"))
        # The host cache has evicted frame zero. Only its model features can serve it.
        (tmp_path / "0.png").unlink()
        if not retained:
            with pytest.raises(FileNotFoundError):
                predictor.add_prompt(session, 0, text="lung")
        else:
            replay = predictor.add_prompt(session, 0, text="lung")["outputs"]
            for key in ("out_probs", "out_boxes_xywh", "out_binary_masks", "out_obj_ids"):
                np.testing.assert_array_equal(replay[key], expected[key])
    finally:
        predictor.close_session(session)
