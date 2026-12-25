#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SpaAnno-v2 model components.

Phase 1 目标：
1. 提供 type-head-only pseudo-spot pretraining 模块；
2. 保留以后接入 v1 cell-mapping path 的接口；
3. 为 v2 可退化到 v1 预留配置项。

当前文件不改动 SpaAnno-v1。
当前文件不包含 spatial graph / DEC / cell-mapping head。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn


EPS = 1e-8


@dataclass
class SpaAnnoV2Config:
    n_genes: int
    n_types: int
    hidden_dim: int = 256
    dropout: float = 0.15
    enable_type_head: bool = True

    # 后续 api_v2.py 会使用这些权重。
    # 当 lambda_sup_pseudo=0, lambda_consistency=0,
    # enable_type_head=False, lambda_entropy=0, lambda_dec=v1 原值时，
    # v2 应退化到 v1 行为。
    lambda_sup_pseudo: float = 1.0
    lambda_consistency: float = 0.05
    lambda_entropy: float = 0.0
    lambda_dec: float = 0.0


class ExpressionTypeEncoder(nn.Module):
    """
    pseudo-stage expression-only encoder.

    pseudo-spots 没有真实空间坐标，所以 Stage 1 只能走：
        expression -> MLP encoder -> type_head
    """

    def __init__(self, n_genes: int, hidden_dim: int = 256, dropout: float = 0.15):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_genes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TypeProportionHead(nn.Module):
    """
    type-level proportion head.

    输出：
        pi: n_samples × n_cell_types
        logits: n_samples × n_cell_types
    """

    def __init__(self, hidden_dim: int, n_types: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, n_types)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.linear(z)
        pi = torch.softmax(logits, dim=1)
        return pi, logits


class SpaAnnoV2TypeModule(nn.Module):
    """
    Phase 1 最小可用模块：
        expression encoder + type proportion head

    不包含：
        spatial graph
        expression graph
        cell-mapping head
        DEC
    """

    def __init__(self, config: SpaAnnoV2Config):
        super().__init__()
        self.config = config

        if not config.enable_type_head:
            raise ValueError(
                "SpaAnnoV2TypeModule 是 type-head-only 模块，"
                "必须 enable_type_head=True。"
            )

        self.expression_encoder = ExpressionTypeEncoder(
            n_genes=config.n_genes,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
        )

        self.type_head = TypeProportionHead(
            hidden_dim=config.hidden_dim,
            n_types=config.n_types,
        )

    def forward_pseudo(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Stage 1 pseudo-spot pretraining forward.

        只走：
            expression encoder -> type head
        """
        z = self.expression_encoder(x)
        pi, logits = self.type_head(z)

        return {
            "z": z,
            "type_probs": pi,
            "type_logits": logits,
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.forward_pseudo(x)


def aggregate_cell_mapping_to_type(
    cell_mapping_probs: torch.Tensor,
    cell_type_index: torch.Tensor,
    n_types: int,
    normalize: bool = True,
) -> torch.Tensor:
    """
    将 cell-level mapping 聚合成 type-level proportions。

    参数
    ----
    cell_mapping_probs:
        n_spots × n_cells

    cell_type_index:
        n_cells，每个 reference cell 的 type index。

    返回
    ----
    type_probs:
        n_spots × n_types
    """
    if cell_mapping_probs.dim() != 2:
        raise ValueError("cell_mapping_probs must be 2D: n_spots × n_cells.")

    if cell_type_index.dim() != 1:
        raise ValueError("cell_type_index must be 1D.")

    n_spots, n_cells = cell_mapping_probs.shape

    if cell_type_index.numel() != n_cells:
        raise ValueError(
            f"cell_type_index length={cell_type_index.numel()} "
            f"does not match n_cells={n_cells}."
        )

    device = cell_mapping_probs.device
    dtype = cell_mapping_probs.dtype

    out = torch.zeros((n_spots, n_types), device=device, dtype=dtype)

    idx = cell_type_index.to(device=device, dtype=torch.long)
    idx_expand = idx.unsqueeze(0).expand(n_spots, n_cells)

    out.scatter_add_(dim=1, index=idx_expand, src=cell_mapping_probs)

    if normalize:
        out = torch.clamp(out, min=EPS)
        out = out / torch.clamp(out.sum(dim=1, keepdim=True), min=EPS)

    return out


def consistency_loss_stopgrad(
    type_head_probs: torch.Tensor,
    cell_mapping_type_probs: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    stop-gradient consistency loss.

    注意：
    cell_mapping_type_probs 必须 detach，
    防止 cell-mapping head 的 sharp bias 反向污染 type-head。
    """
    pred = torch.clamp(type_head_probs, min=EPS)
    pred = pred / torch.clamp(pred.sum(dim=1, keepdim=True), min=EPS)

    target = cell_mapping_type_probs.detach()
    target = torch.clamp(target, min=EPS)
    target = target / torch.clamp(target.sum(dim=1, keepdim=True), min=EPS)

    loss = (pred - target) ** 2

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss

    raise ValueError(f"Unknown reduction: {reduction}")


def entropy_regularizer(
    probs: torch.Tensor,
    sign: str = "sharpen",
) -> torch.Tensor:
    """
    可调 entropy regularizer。

    sign='sharpen':
        返回 +entropy。最小化时降低 entropy，增强 sharpness。

    sign='smooth':
        返回 -entropy。最小化时提高 entropy，增强 smoothness。
    """
    probs = torch.clamp(probs, min=EPS)
    probs = probs / torch.clamp(probs.sum(dim=1, keepdim=True), min=EPS)

    entropy = -torch.sum(probs * torch.log(probs), dim=1).mean()

    if sign == "sharpen":
        return entropy
    if sign == "smooth":
        return -entropy

    raise ValueError("sign must be 'sharpen' or 'smooth'.")
