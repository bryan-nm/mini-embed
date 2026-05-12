"""Evaluation: retrieval R@K + modality-gap diagnostics."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


@torch.no_grad()
def retrieval_recall(
    z_p: torch.Tensor, z_t: torch.Tensor, ks=(1, 5, 10)
) -> Dict[str, float]:
    """Symmetric in-batch retrieval. Inputs are already L2-normalized.

    Recall@K averaged over both retrieval directions.
    """
    sim = z_p @ z_t.t()                                  # [N, N]
    n = sim.size(0)
    target = torch.arange(n, device=sim.device)

    out: Dict[str, float] = {}
    for direction, mat in (("p2t", sim), ("t2p", sim.t())):
        ranks = (mat >= mat.gather(1, target.unsqueeze(1))).sum(dim=1)  # 1-indexed rank
        for k in ks:
            out[f"R@{k}_{direction}"] = (ranks <= k).float().mean().item()
    for k in ks:
        out[f"R@{k}"] = 0.5 * (out[f"R@{k}_p2t"] + out[f"R@{k}_t2p"])
    return out


@torch.no_grad()
def modality_gap_metrics(z_p: torch.Tensor, z_t: torch.Tensor) -> Dict[str, float]:
    """Diagnostics for the CLIP-style modality gap (Liang et al. 2022 etc.).

    All inputs L2-normalized. Reports:
      - gap_l2: ||mean(z_p) - mean(z_t)||_2  (the headline gap)
      - mean_pos_cos: cosine similarity of positive pairs
      - mean_neg_cos: mean cosine similarity off-diagonal
      - mean_intra_p_cos / mean_intra_t_cos: within-modality mean similarity
      - alignment (Wang & Isola): E ||z_p - z_t||^2 on positives
      - uniformity_p / uniformity_t: log E exp(-2 ||z_i - z_j||^2)
    """
    n = z_p.size(0)
    mu_p = z_p.mean(dim=0)
    mu_t = z_t.mean(dim=0)
    gap_l2 = (mu_p - mu_t).norm(p=2).item()

    pos = (z_p * z_t).sum(dim=-1)                        # [N]
    cross = z_p @ z_t.t()                                # [N, N]
    eye = torch.eye(n, device=cross.device, dtype=torch.bool)
    mean_pos_cos = pos.mean().item()
    mean_neg_cos = cross.masked_fill(eye, 0.0).sum().item() / max(n * (n - 1), 1)

    intra_p = (z_p @ z_p.t()).masked_fill(eye, 0.0).sum().item() / max(n * (n - 1), 1)
    intra_t = (z_t @ z_t.t()).masked_fill(eye, 0.0).sum().item() / max(n * (n - 1), 1)

    align_sq = ((z_p - z_t) ** 2).sum(dim=-1).mean().item()

    def _uniformity(z: torch.Tensor, t: float = 2.0) -> float:
        sq_dists = torch.cdist(z, z, p=2) ** 2
        sq_dists = sq_dists[~eye].view(n, n - 1)
        return torch.log(torch.exp(-t * sq_dists).mean()).item()

    return {
        "gap_l2": gap_l2,
        "mean_pos_cos": mean_pos_cos,
        "mean_neg_cos": mean_neg_cos,
        "mean_intra_p_cos": intra_p,
        "mean_intra_t_cos": intra_t,
        "alignment_sq": align_sq,
        "uniformity_p": _uniformity(z_p),
        "uniformity_t": _uniformity(z_t),
    }


@torch.no_grad()
def evaluate_split(
    model,
    loader,
    device: torch.device,
    encoders=None,
    max_protein_tokens: int = 512,
    max_text_tokens: int = 512,
) -> Dict[str, float]:
    """Run a full eval pass. Works for both cached and live modes.

    encoders: optional tuple (text_model, text_tok, prot_model, prot_tok) when live.
    """
    model.eval()
    z_ps, z_ts = [], []
    for batch in loader:
        if "protein_h" in batch:
            ph = batch["protein_h"].to(device)
            th = batch["text_h"].to(device)
        else:
            if encoders is None:
                raise RuntimeError("encoders required for live eval")
            from src.encoders import encode_protein_batch, encode_text_batch
            text_model, text_tok, prot_model, prot_tok = encoders
            th = encode_text_batch(text_model, text_tok, batch["text"], device, max_text_tokens)
            ph = encode_protein_batch(prot_model, prot_tok, batch["protein"], device, max_protein_tokens)
        z_p, z_t = model(ph, th)
        z_ps.append(z_p.float().cpu())
        z_ts.append(z_t.float().cpu())

    z_p = torch.cat(z_ps, dim=0)
    z_t = torch.cat(z_ts, dim=0)

    metrics: Dict[str, float] = {}
    metrics.update(retrieval_recall(z_p, z_t))
    metrics.update(modality_gap_metrics(z_p, z_t))
    return metrics
