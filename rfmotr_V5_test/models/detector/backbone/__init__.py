# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------

from typing import Dict, List

import torch
from torch import nn


from models.detector.util.misc import NestedTensor
from detector.model.position_encoding import build_position_encoding
from detector.backbone.backbone import *
from typing import Callable

class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)
        self._export = False

    def forward(self, tensor_list: NestedTensor):
        """ """
        x = self[0](tensor_list)
        pos = []
        for x_ in x:
            pos.append(self[1](x_, align_dim_orders=False).to(x_.tensors.dtype))
        return x, pos

    def export(self):
        self._export = True
        self._forward_origin = self.forward
        self.forward = self.forward_export
        for name, m in self.named_modules():
            if (
                hasattr(m, "export")
                and isinstance(m.export, Callable)
                and hasattr(m, "_export")
                and not m._export
            ):
                m.export()

    def forward_export(self, inputs: torch.Tensor):
        feats, masks = self[0](inputs)
        poss = []
        for feat, mask in zip(feats, masks):
            poss.append(self[1](mask, align_dim_orders=False).to(feat.dtype))
        return feats, None, poss





def build_backbone(config):
    """
    Build the DINOv2 backbone + positional encoding joiner
    from a flat YAML-style config dictionary.
    """

    # Fallback if POSITION_EMBEDDING not specified in YAML
    pos_type = config.get("POSITION_EMBEDDING", "sine")
    pos_encoding = build_position_encoding(config["HIDDEN_DIM"], pos_type)

    backbone = Backbone(
        name=config["ENCODER"],
        pretrained_encoder=config.get("PRETRAINED_ENCODER"),
        window_block_indexes=config["WINDOW_BLOCK_INDEXES"],
        drop_path=config["DROP_PATH"],
        out_channels=config["OUT_CHANNELS"],
        out_feature_indexes=config["OUT_FEATURE_INDEXES"],
        projector_scale=config["PROJECTOR_SCALE"],
        use_cls_token=config["USE_CLS_TOKEN"],
        freeze_encoder=config["FREEZE_ENCODER"],
        layer_norm=config["LAYER_NORM"],
        target_shape=tuple(config["TARGET_SHAPE"]),
        rms_norm=config["RMS_NORM"],
        backbone_lora=config["BACKBONE_LORA"],
        gradient_checkpointing=config["GRADIENT_CHECKPOINTING"],
        load_dinov2_weights=config["LOAD_DINOV2_WEIGHTS"],
        patch_size=config["PATCH_SIZE"],
        num_windows=config["NUM_WINDOWS"],
        positional_encoding_size=config["POSITIONAL_ENCODING_SIZE"],
    )

    return Joiner(backbone, pos_encoding)

