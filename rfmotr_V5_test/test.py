# test_backbone_decoder_rf.py
import torch
from models.detector.util.misc import NestedTensor
from models.detector.backbone.backbone import Backbone
from models.detector.model.decoder_rf import TransformerDecoder, TransformerDecoderLayer


def test_backbone_to_decoder():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n🧩 [TEST] Backbone → DecoderRF on {device}")

    # === 1️⃣ Create dummy NestedTensor input ===
    B, C, H, W = 1, 3, 640, 640
    tensors = torch.randn(B, C, H, W, device=device)
    mask = torch.zeros((B, H, W), dtype=torch.bool, device=device)
    nested = NestedTensor(tensors, mask)

    # === 2️⃣ Initialize backbone ===
    backbone = Backbone(
        name="dinov2_small",
        out_feature_indexes=[2, 3, 4],
        projector_scale=["P3", "P4", "P5"],
        target_shape=(H, W),
        pretrained_encoder=None,
        load_dinov2_weights=False
    ).to(device)

    backbone.eval()
    with torch.no_grad():
        backbone_out = backbone(nested)

    print("✅ Backbone forward success.")
    print(f"Backbone output type: {type(backbone_out)} (len={len(backbone_out)})")
    for i, feat in enumerate(backbone_out):
        print(f" └─ Level {i}: feature {tuple(feat.tensors.shape)}, mask {tuple(feat.mask.shape)}")

    # === 3️⃣ Prepare features for decoder ===
    # Flatten and concatenate multi-level features
    srcs, masks = [], []
    for feat in backbone_out:
        srcs.append(feat.tensors.flatten(2).transpose(1, 2))  # (B, H*W, C)
        masks.append(feat.mask.flatten(1))                    # (B, H*W)

    src = torch.cat(srcs, dim=1)  # (B, sum(H*W), C)
    src_mask = torch.cat(masks, dim=1)
    num_levels = len(srcs)
    spatial_shapes = torch.tensor(
        [[f.tensors.shape[2], f.tensors.shape[3]] for f in backbone_out],
        device=device, dtype=torch.long
    )
    level_start_index = torch.cat(
        [spatial_shapes.new_zeros(1), spatial_shapes.prod(1).cumsum(0)[:-1]]
    )
    valid_ratios = torch.ones(B, num_levels, 2, device=device)

    # === 4️⃣ Initialize a simple decoder ===
    decoder_layer = TransformerDecoderLayer(
        d_model=256, sa_nhead=8, ca_nhead=8, num_feature_levels=num_levels
    )
    decoder = TransformerDecoder(
        decoder_layer=decoder_layer,
        num_layers=2,
        d_model=256,
        return_intermediate=True
    ).to(device)

    # === 5️⃣ Dummy queries & reference points ===
    Nq = 100
    tgt = torch.randn(B, Nq, 256, device=device)
    reference_points = torch.rand(B, Nq, 4, device=device)
    query_pos = torch.randn(B, Nq, 256, device=device)
    query_mask = torch.zeros(B, Nq, dtype=torch.bool, device=device)

    # === 6️⃣ Forward pass through decoder ===
    with torch.no_grad():
        hs, refpoints, inter_queries = decoder(
            tgt=tgt,
            reference_points=reference_points,
            src=src,
            src_spatial_shapes=spatial_shapes,
            src_level_start_index=level_start_index,
            src_valid_ratios=valid_ratios,
            query_pos=query_pos,
            query_mask=query_mask,
            src_padding_mask=src_mask
        )

    # === 7️⃣ Output summary ===
    print("\n✅ Decoder forward success.")
    print(f"hs shape: {tuple(hs.shape)}")            # (n_layers, B, Nq, C)
    print(f"refpoints shape: {tuple(refpoints.shape)}")
    print(f"inter_queries shape: {tuple(inter_queries.shape)}")


if __name__ == "__main__":
    test_backbone_to_decoder()
