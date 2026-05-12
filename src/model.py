"""Projection heads. These are the only trainable parameters."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return F.normalize(x, p=2, dim=-1)


class MiniEmbed(nn.Module):
    """Two projection heads + a learnable contrastive temperature (log-scale)."""

    def __init__(
        self,
        text_hidden: int,
        protein_hidden: int,
        proj_hidden: int,
        embed_dim: int,
        dropout: float,
        init_temperature: float,
        max_temperature: float,
    ):
        super().__init__()
        self.text_head = ProjectionHead(text_hidden, proj_hidden, embed_dim, dropout)
        self.protein_head = ProjectionHead(protein_hidden, proj_hidden, embed_dim, dropout)

        # logit_scale = log(1/tau). Following CLIP, learnable + clamped.
        init_logit_scale = math.log(1.0 / init_temperature)
        self.logit_scale = nn.Parameter(torch.tensor(init_logit_scale, dtype=torch.float32))
        self.max_logit_scale = math.log(max_temperature)

    def forward(self, protein_h: torch.Tensor, text_h: torch.Tensor):
        z_p = self.protein_head(protein_h)
        z_t = self.text_head(text_h)
        return z_p, z_t

    def clamp_temperature(self) -> None:
        with torch.no_grad():
            self.logit_scale.clamp_(max=self.max_logit_scale)
