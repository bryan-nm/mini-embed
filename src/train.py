"""Two-phase training:
  Phase 1 (warmup): pairwise alignment loss only.
  Phase 2 (main): symmetric InfoNCE + small auxiliary alignment loss.

Caching:
  --use-cache / --no-cache toggles between reading precomputed encoder outputs
  (fast) and running the frozen encoders live each step (portable smoke test).

Usage:
  python -m src.train --use-cache
  python -m src.train --no-cache --subset-size 256 --batch-size 32
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import default_cfg, Cfg
from src.data import (
    CachedPairsDataset,
    Pair,
    RawPairsDataset,
    cached_collate,
    load_pairs,
    load_splits,
    make_splits,
    raw_collate,
    save_splits,
)
from src.evaluate import evaluate_split
from src.losses import alignment_loss, info_nce_loss
from src.model import MiniEmbed


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------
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


def autocast_ctx(device: torch.device):
    if device.type in ("cuda", "xpu"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    # No autocast on CPU/MPS (MPS bf16 support is uneven; CPU stays fp32).
    return torch.autocast(device_type="cpu", enabled=False)


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Data construction
# ---------------------------------------------------------------------------
def build_dataloaders(cfg: Cfg, args, splits_path: Path):
    if cfg.train.use_cache:
        cache = Path(cfg.train.cache_dir)
        protein_emb = torch.load(cache / "protein_emb.pt", map_location="cpu")
        n = protein_emb.shape[0]
        del protein_emb
        print(f"[train] using cache at {cache}; n={n}")
    else:
        # In live mode we may want to subset for a local smoke test.
        pairs = load_pairs(cfg.data.protein_file, cfg.data.text_file, subset_size=cfg.data.subset_size)
        n = len(pairs)
        print(f"[train] live mode; loaded {n} pairs")

    if splits_path.exists():
        splits = load_splits(str(splits_path))
        if max(max(v) for v in splits.values() if v) >= n:
            print("[train] splits file out of range; recomputing")
            splits = make_splits(n, cfg.data.splits, cfg.data.seed)
            save_splits(splits, str(splits_path))
    else:
        splits = make_splits(n, cfg.data.splits, cfg.data.seed)
        save_splits(splits, str(splits_path))

    if cfg.train.use_cache:
        train_ds = CachedPairsDataset(cfg.train.cache_dir, splits["train"])
        val_ds = CachedPairsDataset(cfg.train.cache_dir, splits["val"])
        collate = cached_collate
        batch_size = cfg.train.batch_size
    else:
        train_ds = RawPairsDataset(pairs, splits["train"])
        val_ds = RawPairsDataset(pairs, splits["val"])
        collate = raw_collate
        batch_size = cfg.train.live_batch_size

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=cfg.train.num_workers, collate_fn=collate, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=cfg.train.num_workers, collate_fn=collate,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Train / eval loop
# ---------------------------------------------------------------------------
def step_batch(model, batch, device, encoders, max_protein_tokens, max_text_tokens):
    if "protein_h" in batch:
        ph = batch["protein_h"].to(device)
        th = batch["text_h"].to(device)
    else:
        from src.encoders import encode_protein_batch, encode_text_batch
        text_model, text_tok, prot_model, prot_tok = encoders
        th = encode_text_batch(text_model, text_tok, batch["text"], device, max_text_tokens)
        ph = encode_protein_batch(prot_model, prot_tok, batch["protein"], device, max_protein_tokens)
    z_p, z_t = model(ph, th)
    return z_p, z_t


def main() -> None:
    cfg = default_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=cfg.train.device)
    ap.add_argument("--use-cache", dest="use_cache", action="store_true", default=cfg.train.use_cache)
    ap.add_argument("--no-cache", dest="use_cache", action="store_false")
    ap.add_argument("--cache-dir", default=cfg.train.cache_dir)
    ap.add_argument("--ckpt-dir", default=cfg.train.ckpt_dir)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--subset-size", type=int, default=cfg.data.subset_size)
    ap.add_argument("--phase1-epochs", type=int, default=cfg.train.phase1_epochs)
    ap.add_argument("--phase2-epochs", type=int, default=cfg.train.phase2_epochs)
    ap.add_argument("--lr", type=float, default=cfg.train.lr)
    ap.add_argument("--seed", type=int, default=cfg.data.seed)
    args = ap.parse_args()

    cfg.train.use_cache = args.use_cache
    cfg.train.cache_dir = args.cache_dir
    cfg.train.ckpt_dir = args.ckpt_dir
    cfg.data.subset_size = args.subset_size
    cfg.train.phase1_epochs = args.phase1_epochs
    cfg.train.phase2_epochs = args.phase2_epochs
    cfg.train.lr = args.lr
    cfg.data.seed = args.seed
    if args.batch_size is not None:
        if cfg.train.use_cache:
            cfg.train.batch_size = args.batch_size
        else:
            cfg.train.live_batch_size = args.batch_size

    torch.manual_seed(cfg.data.seed)
    device = pick_device(args.device)
    print(f"[train] device={device}  use_cache={cfg.train.use_cache}")

    ckpt_dir = Path(cfg.train.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    splits_path = Path(cfg.train.cache_dir if cfg.train.use_cache else "data") / "splits.json"
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_dataloaders(cfg, args, splits_path)

    # Live encoders (only needed when use_cache=False)
    encoders = None
    if not cfg.train.use_cache:
        from src.encoders import load_protein_encoder, load_text_encoder
        text_model, text_tok = load_text_encoder(cfg.model.text_encoder_path, device)
        prot_model, prot_tok = load_protein_encoder(cfg.model.protein_encoder_path, device)
        encoders = (text_model, text_tok, prot_model, prot_tok)

    model = MiniEmbed(
        text_hidden=cfg.model.text_hidden,
        protein_hidden=cfg.model.protein_hidden,
        proj_hidden=cfg.model.proj_hidden,
        embed_dim=cfg.model.embed_dim,
        dropout=cfg.model.dropout,
        init_temperature=cfg.train.init_temperature,
        max_temperature=cfg.train.max_temperature,
    ).to(device)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] trainable params: {n_train_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    total_epochs = cfg.train.phase1_epochs + cfg.train.phase2_epochs
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = total_epochs * steps_per_epoch
    warmup_steps = max(int(cfg.train.warmup_frac * total_steps), 1)

    global_step = 0
    log = []
    for epoch in range(total_epochs):
        in_phase1 = epoch < cfg.train.phase1_epochs
        phase_name = "P1-align" if in_phase1 else "P2-NCE"
        model.train()
        t0 = time.time()
        for it, batch in enumerate(train_loader):
            lr = cosine_warmup_lr(global_step, total_steps, warmup_steps, cfg.train.lr)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(device):
                z_p, z_t = step_batch(
                    model, batch, device, encoders,
                    cfg.data.max_protein_tokens, cfg.data.max_text_tokens,
                )
                if in_phase1:
                    loss_align = alignment_loss(z_p, z_t)
                    loss = loss_align
                    loss_nce = torch.zeros((), device=device)
                    acc = torch.zeros((), device=device)
                else:
                    loss_nce, acc = info_nce_loss(z_p, z_t, model.logit_scale)
                    loss_align = alignment_loss(z_p, z_t)
                    loss = loss_nce + cfg.train.align_aux_weight * loss_align

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            model.clamp_temperature()
            global_step += 1

            if (it + 1) % cfg.train.log_every == 0 or it == 0:
                msg = (
                    f"[{phase_name}] epoch={epoch} step={it+1}/{steps_per_epoch} "
                    f"lr={lr:.2e} loss={loss.item():.4f} "
                    f"align={loss_align.item():.4f} nce={loss_nce.item():.4f} "
                    f"acc@1={acc.item():.3f} tau={1.0/model.logit_scale.exp().item():.4f}"
                )
                print(msg, flush=True)

        dt = time.time() - t0
        print(f"[{phase_name}] epoch={epoch} done in {dt:.1f}s")

        if cfg.train.eval_every_epoch:
            metrics = evaluate_split(
                model, val_loader, device, encoders,
                cfg.data.max_protein_tokens, cfg.data.max_text_tokens,
            )
            short = {k: round(v, 4) for k, v in metrics.items() if k in (
                "R@1", "R@5", "R@10", "gap_l2",
                "mean_pos_cos", "mean_neg_cos", "alignment_sq",
            )}
            print(f"[val] epoch={epoch}  {short}")
            log.append({"epoch": epoch, "phase": phase_name, **metrics})

        ckpt_path = ckpt_dir / f"epoch{epoch:02d}.pt"
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "cfg": cfg.__dict__,
        }, ckpt_path)
        print(f"[ckpt] saved {ckpt_path}")

    with open(ckpt_dir / "train_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print("[train] done")


if __name__ == "__main__":
    main()
