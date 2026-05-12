"""One-shot script: run frozen encoders over the whole dataset, save pooled outputs.

Output files (under cache_dir):
  protein_emb.pt   torch.float32 tensor [N, 640]
  text_emb.pt      torch.float32 tensor [N, 768]
  pair_ids.json    list of UniProt IDs, one per row

Usage:
    python -m src.precompute --batch-size 32 --subset-size 1024
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

# allow `python -m src.precompute` from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import default_cfg
from src.data import load_pairs
from src.encoders import (
    encode_protein_batch,
    encode_text_batch,
    load_protein_encoder,
    load_text_encoder,
)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def main() -> None:
    cfg = default_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cfg.train.device)
    ap.add_argument("--cache-dir", default=cfg.train.cache_dir)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--subset-size", type=int, default=cfg.data.subset_size)
    ap.add_argument("--max-text-tokens", type=int, default=cfg.data.max_text_tokens)
    ap.add_argument("--max-protein-tokens", type=int, default=cfg.data.max_protein_tokens)
    args = ap.parse_args()

    device = pick_device(args.device)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[precompute] device={device}  cache_dir={cache_dir}")

    pairs = load_pairs(cfg.data.protein_file, cfg.data.text_file, subset_size=args.subset_size)
    n = len(pairs)
    print(f"[precompute] loaded {n} pairs")

    print("[precompute] loading text encoder (BioLinkBERT-base)...")
    text_model, text_tok = load_text_encoder(cfg.model.text_encoder_path, device)
    print("[precompute] loading protein encoder (SaAMPLIFY_120M)...")
    prot_model, prot_tok = load_protein_encoder(cfg.model.protein_encoder_path, device)

    protein_emb = torch.empty(n, cfg.model.protein_hidden, dtype=torch.float32)
    text_emb = torch.empty(n, cfg.model.text_hidden, dtype=torch.float32)
    ids = [p.uid for p in pairs]

    bs = args.batch_size
    t0 = time.time()
    last_log = t0
    for start in range(0, n, bs):
        end = min(start + bs, n)
        chunk = pairs[start:end]

        t_emb = encode_text_batch(
            text_model, text_tok,
            [c.text for c in chunk],
            device, args.max_text_tokens,
        )
        p_emb = encode_protein_batch(
            prot_model, prot_tok,
            [c.protein for c in chunk],
            device, args.max_protein_tokens,
        )
        text_emb[start:end] = t_emb.float().cpu()
        protein_emb[start:end] = p_emb.float().cpu()

        now = time.time()
        if now - last_log > 5.0 or end == n:
            rate = end / max(now - t0, 1e-6)
            eta = (n - end) / max(rate, 1e-6)
            print(f"[precompute] {end}/{n}  {rate:.1f} pairs/s  eta={eta/60:.1f} min")
            last_log = now

    torch.save(protein_emb, cache_dir / "protein_emb.pt")
    torch.save(text_emb, cache_dir / "text_emb.pt")
    with open(cache_dir / "pair_ids.json", "w") as f:
        json.dump(ids, f)
    print(f"[precompute] wrote {cache_dir}/protein_emb.pt ({tuple(protein_emb.shape)})")
    print(f"[precompute] wrote {cache_dir}/text_emb.pt    ({tuple(text_emb.shape)})")


if __name__ == "__main__":
    main()
