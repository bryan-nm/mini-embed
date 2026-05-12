"""Alignment loss (Phase 1) and global contrastive loss (Phase 2).

Both losses assume inputs are already L2-normalized in dim=-1 (the projection
heads do this). The alignment loss is MSE on the normalized vectors, which is
equivalent up to scale to (1 - cosine_similarity) and pulls paired embeddings
toward each other directly. The contrastive loss is symmetric CLIP-style
InfoNCE with a learnable temperature (logit_scale).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def alignment_loss(z_p: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """MSE between paired L2-normalized embeddings. Shape: [B, D] each."""
    return F.mse_loss(z_p, z_t)


def info_nce_loss(
    z_p: torch.Tensor,
    z_t: torch.Tensor,
    logit_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric CLIP-style contrastive loss with in-batch negatives.

    Returns (loss, accuracy@1 averaged over both directions).
    """
    scale = logit_scale.exp()
    logits_pt = scale * z_p @ z_t.t()  # [B, B]; rows index protein, cols index text
    logits_tp = logits_pt.t()

    target = torch.arange(z_p.size(0), device=z_p.device)
    loss_pt = F.cross_entropy(logits_pt, target)
    loss_tp = F.cross_entropy(logits_tp, target)
    loss = 0.5 * (loss_pt + loss_tp)

    with torch.no_grad():
        acc_pt = (logits_pt.argmax(dim=-1) == target).float().mean()
        acc_tp = (logits_tp.argmax(dim=-1) == target).float().mean()
        acc = 0.5 * (acc_pt + acc_tp)

    return loss, acc
