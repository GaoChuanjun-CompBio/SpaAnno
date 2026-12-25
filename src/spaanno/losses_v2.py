#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Losses and metrics for SpaAnno-v2.

Phase 1 目标
------------
用于 type-head-only pseudo-spot pretraining：

    pseudo expression → MLP/type encoder → type_head → proportions

本文件不依赖 spatial graph，不依赖 cell-mapping head，不依赖 DEC。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


EPS = 1e-8


def safe_normalize_probs(p: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """
    将输入裁剪并重新归一化，保证是合法概率分布。
    """
    p = torch.clamp(p, min=eps)
    p = p / torch.clamp(p.sum(dim=1, keepdim=True), min=eps)
    return p


def l1_proportion_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    L1 loss on proportions.
    """
    pred = safe_normalize_probs(pred)
    target = safe_normalize_probs(target)
    return torch.mean(torch.abs(pred - target))


def kl_true_to_pred_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    KL(target || pred).

    这里 target 是 ground-truth proportion，pred 是模型输出。
    """
    pred = safe_normalize_probs(pred)
    target = safe_normalize_probs(target)

    log_pred = torch.log(pred)
    return F.kl_div(
        log_pred,
        target,
        reduction="batchmean",
    )


def jsd_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Jensen-Shannon divergence.

    JSD = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    M = 0.5 * (P + Q)
    """
    pred = safe_normalize_probs(pred)
    target = safe_normalize_probs(target)

    m = 0.5 * (pred + target)
    log_m = torch.log(torch.clamp(m, min=EPS))

    kl_pred_m = F.kl_div(
        log_m,
        pred,
        reduction="batchmean",
    )
    kl_target_m = F.kl_div(
        log_m,
        target,
        reduction="batchmean",
    )

    return 0.5 * (kl_pred_m + kl_target_m)


def entropy_mean(
    pred: torch.Tensor,
) -> torch.Tensor:
    """
    Mean entropy of predicted proportions.

    后续可作为 entropy regularizer。
    当前 pretraining smoke test 只记录，不强制使用。
    """
    pred = safe_normalize_probs(pred)
    return -torch.sum(pred * torch.log(torch.clamp(pred, min=EPS)), dim=1).mean()


def supervised_pseudo_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lambda_l1: float = 1.0,
    lambda_jsd: float = 1.0,
    lambda_kl: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    pseudo-spot supervised training loss.

    默认：
        L = L1 + JSD + 0.5 * KL(true || pred)
    """
    pred = safe_normalize_probs(pred)
    target = safe_normalize_probs(target)

    l1 = l1_proportion_loss(pred, target)
    jsd = jsd_loss(pred, target)
    kl = kl_true_to_pred_loss(pred, target)

    total = lambda_l1 * l1 + lambda_jsd * jsd + lambda_kl * kl

    return {
        "loss": total,
        "l1": l1,
        "jsd": jsd,
        "kl": kl,
        "entropy": entropy_mean(pred),
    }


@torch.no_grad()
def rmse_metric(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    pred = safe_normalize_probs(pred)
    target = safe_normalize_probs(target)
    return torch.sqrt(torch.mean((pred - target) ** 2))


@torch.no_grad()
def mae_metric(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    pred = safe_normalize_probs(pred)
    target = safe_normalize_probs(target)
    return torch.mean(torch.abs(pred - target))


@torch.no_grad()
def pearson_flat_metric(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Flatten 后的 Pearson correlation。
    """
    pred = safe_normalize_probs(pred).reshape(-1)
    target = safe_normalize_probs(target).reshape(-1)

    pred_c = pred - pred.mean()
    target_c = target - target.mean()

    denom = torch.sqrt(torch.sum(pred_c ** 2) * torch.sum(target_c ** 2))
    return torch.sum(pred_c * target_c) / torch.clamp(denom, min=EPS)


@torch.no_grad()
def ccc_flat_metric(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """
    Flatten 后的 Lin's Concordance Correlation Coefficient.
    """
    pred = safe_normalize_probs(pred).reshape(-1)
    target = safe_normalize_probs(target).reshape(-1)

    mean_pred = pred.mean()
    mean_target = target.mean()

    var_pred = torch.mean((pred - mean_pred) ** 2)
    var_target = torch.mean((target - mean_target) ** 2)

    cov = torch.mean((pred - mean_pred) * (target - mean_target))

    denom = var_pred + var_target + (mean_pred - mean_target) ** 2
    return 2.0 * cov / torch.clamp(denom, min=EPS)


@torch.no_grad()
def jsd_metric(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    return jsd_loss(pred, target)


@torch.no_grad()
def summarize_proportion_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> Dict[str, float]:
    """
    返回常用 pseudo proportion 评估指标。
    """
    pred = safe_normalize_probs(pred)
    target = safe_normalize_probs(target)

    out = {
        "rmse": float(rmse_metric(pred, target).detach().cpu()),
        "mae": float(mae_metric(pred, target).detach().cpu()),
        "jsd": float(jsd_metric(pred, target).detach().cpu()),
        "pearson_flat": float(pearson_flat_metric(pred, target).detach().cpu()),
        "ccc_flat": float(ccc_flat_metric(pred, target).detach().cpu()),
        "entropy_mean": float(entropy_mean(pred).detach().cpu()),
        "pred_max_mean": float(pred.max(dim=1).values.mean().detach().cpu()),
        "target_max_mean": float(target.max(dim=1).values.mean().detach().cpu()),
    }
    return out
