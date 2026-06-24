# -*- coding: utf-8 -*-
import os
from collections import OrderedDict

import torch
import torch.nn as nn

from utils import import_class


class DualFusionNet(nn.Module):
    """
    双分支融合：
    - rgb_model: 你前一段 RGB 视频帧模型
    - graph_model: 你后一段 GCN-DevLSTM 模型
    - 两路都返回特征，再拼接后做最终三分类
    """

    def __init__(self,
                 rgb_model,
                 rgb_model_args,
                 graph_model,
                 graph_model_args,
                 num_class=3,
                 hidden_dim=256,
                 dropout=0.5,
                 freeze_backbone=False,
                 rgb_weights=None,
                 graph_weights=None):
        super().__init__()

        RGBModel = import_class(rgb_model)
        GraphModel = import_class(graph_model)

        self.rgb_branch = RGBModel(**rgb_model_args)
        self.graph_branch = GraphModel(**graph_model_args)

        self.rgb_proj = nn.Linear(256, hidden_dim)
        self.graph_proj = nn.Linear(256, hidden_dim)

        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_class)
        )

        if rgb_weights is not None:
            self._load_pretrained(self.rgb_branch, rgb_weights)

        if graph_weights is not None:
            self._load_pretrained(self.graph_branch, graph_weights)

        if freeze_backbone:
            for p in self.rgb_branch.parameters():
                p.requires_grad = False
            for p in self.graph_branch.parameters():
                p.requires_grad = False

    @staticmethod
    def _load_pretrained(model, weight_path):
        if weight_path is None or (not os.path.isfile(weight_path)):
            return
        state = torch.load(weight_path, map_location='cpu')
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']

        new_state = OrderedDict()
        for k, v in state.items():
            new_state[k.replace('module.', '')] = v

        model_state = model.state_dict()
        filtered = {}
        for k, v in new_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                filtered[k] = v

        model_state.update(filtered)
        model.load_state_dict(model_state)

    def forward(self, rgb_x, graph_x, mask=None, A=None, return_feat=False):
        # RGB 分支特征
        rgb_feat = self.rgb_branch(rgb_x, return_feat=True)
        # 图分支特征
        graph_feat = self.graph_branch(graph_x, A=A, mask=mask, return_feat=True)
        w_rgb = 0.7
        w_graph = 0.3

        if rgb_feat.dim() > 2:
            rgb_feat = rgb_feat.flatten(1)
        if graph_feat.dim() > 2:
            graph_feat = graph_feat.flatten(1)
        rgb_feat = self.rgb_proj(rgb_feat)
        graph_feat = self.graph_proj(graph_feat)

        #fused_feat = torch.cat([rgb_feat, graph_feat], dim=1)
        fused_feat = torch.cat([w_rgb * rgb_feat, w_graph * graph_feat], dim=1)
        logits = self.classifier(fused_feat)

        if return_feat:
            return logits, rgb_feat, graph_feat, fused_feat
        return logits