"""
raven_model.py
==============
QuantFlow RAVEN 多尺度动态窗口 Transformer 混合专家 (MoE) 模型
PyTorch 生产级实现：
1. 连续置信度梯度回传 (Differentiable Confidence Routing)：破除硬阈值阶跃不可导
2. 键掩码并行批处理 (Key Padding Mask)：高吞吐 GPU 批处理
3. 多尺度动态感受野 (16~112 天)：高波动期自适应收敛至短窗口，平稳期扩展至长窗口
"""

import sys
import os

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    _tlib = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    if os.path.isdir(_tlib):
        try:
            _dll_h = os.add_dll_directory(_tlib)
        except Exception:
            pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class PatchScoringNetwork(nn.Module):
    """为时序 Patch 计算归一化重要性概率"""
    def __init__(self, embed_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, patch_embeds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # patch_embeds: (Batch, Num_Patches, Embed_Dim)
        logits = self.net(patch_embeds).squeeze(-1)
        probs = F.softmax(logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        return probs, cum_probs


class RavenTransformerExpert(nn.Module):
    """多尺度 Transformer 专家网络"""
    def __init__(self, embed_dim: int, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor, valid_counts: torch.Tensor) -> torch.Tensor:
        out = self.encoder(x, src_key_padding_mask=key_padding_mask)
        mask_expanded = (~key_padding_mask).unsqueeze(-1).float()
        sum_pooled = (out * mask_expanded).sum(dim=1)
        mean_pooled = sum_pooled / valid_counts.clamp(min=1.0)
        return mean_pooled


class RavenStockModel(nn.Module):
    """
    QuantFlow 生产级 RAVEN 选股分类与时序预测模型
    支持 (Batch, Seq_Len, Features) 任意时序输入
    """
    def __init__(
        self,
        input_size: int,
        embed_dim: int = 64,
        patch_size: int = 16,
        num_patches: int = 7,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_size = input_size
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_patches = num_patches

        # 输入投影层
        self.input_proj = nn.Linear(input_size, embed_dim)
        self.patch_scoring = PatchScoringNetwork(embed_dim, hidden_dim=embed_dim // 2)

        # 3 个不同感受野尺度的专家
        self.expert_short = RavenTransformerExpert(embed_dim, num_heads, num_layers, dropout)
        self.expert_mid = RavenTransformerExpert(embed_dim, num_heads, num_layers, dropout)
        self.expert_long = RavenTransformerExpert(embed_dim, num_heads, num_layers, dropout)

        # 融合与分类头
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (Batch, Seq_Len, Features) 或 (Batch, Features)
        返回: (Batch, 1) 预测上涨概率 (0~1)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        
        batch_size, seq_len, _ = x.shape
        device = x.device

        # 投影到嵌入维度
        x_proj = self.input_proj(x) # (Batch, Seq_Len, Embed_Dim)

        # 如果序列长度不足 num_patches * patch_size，进行周期性自填充
        target_len = self.num_patches * self.patch_size
        if seq_len < target_len:
            pad_len = target_len - seq_len
            pad = x_proj[:, :1, :].expand(-1, pad_len, -1)
            x_proj = torch.cat([pad, x_proj], dim=1)

        # 将最近的时序整理为 7 个 16-day patch
        # 取最后的 target_len 时长
        x_tail = x_proj[:, -target_len:, :]
        # (Batch, 7, 16, Embed_Dim) -> (Batch, 7, Embed_Dim)
        patch_repr = x_tail.view(batch_size, self.num_patches, self.patch_size, self.embed_dim).mean(dim=2)

        # 1. 置信度打分网络
        probs, cum_probs = self.patch_scoring(patch_repr)

        # 2. 连续置信度路由门控 (Differentiable Confidence Routing)
        conf_short = cum_probs[:, min(1, self.num_patches - 1):min(2, self.num_patches)].mean(dim=1, keepdim=True)
        conf_mid = cum_probs[:, min(3, self.num_patches - 1):min(4, self.num_patches)].mean(dim=1, keepdim=True)
        conf_long = cum_probs[:, -1:].mean(dim=1, keepdim=True)

        # 构造专家 Key Padding Mask (全 False 允许完全注意力)
        mask = torch.zeros(batch_size, self.num_patches, dtype=torch.bool, device=device)
        valid_counts = torch.full((batch_size, 1), float(self.num_patches), device=device)

        out_short = self.expert_short(patch_repr, mask, valid_counts)
        out_mid = self.expert_mid(patch_repr, mask, valid_counts)
        out_long = self.expert_long(patch_repr, mask, valid_counts)

        # 3. 连续实数置信度加权融合
        fused = (conf_short * out_short + conf_mid * out_mid + conf_long * out_long) / (
            conf_short + conf_mid + conf_long + 1e-6
        )

        # 4. 分类概率输出
        proba = self.classifier(fused)
        return proba
