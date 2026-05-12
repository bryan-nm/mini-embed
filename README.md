# mini-embed

Pilot for a two-phase multimodal protein/text embedding model. Frozen encoders
(BioLinkBERT-base for text, SaAMPLIFY_120M for protein) feed two small projection
heads into a shared 32-d L2-normalized space. Trained in two phases to guard
against the modality gap:

1. **Phase 1 (alignment warmup):** MSE on the L2-normalized paired embeddings.
2. **Phase 2 (contrastive):** symmetric CLIP-style InfoNCE with a learnable
   temperature, plus a small auxiliary alignment loss (`align_aux_weight=0.1`).

The encoders are never updated. Their pooled outputs can be precomputed once
and cached to disk; flip `--use-cache` / `--no-cache` to choose.

## Layout

```
mini-embed/
├── config.py             # dataclass defaults; override via CLI flags
├── src/
│   ├── data.py           # SwissProtCLAP loader + cached/raw datasets
│   ├── encoders.py       # frozen text + protein encoders, pooling
│   ├── model.py          # projection heads + learnable temperature
│   ├── losses.py         # alignment + InfoNCE
│   ├── precompute.py     # cache builder
│   ├── train.py          # two-phase trainer
│   └── evaluate.py       # R@K + modality-gap metrics
```

## Quick start (local smoke test on Mac, no cache)

```
python -m src.train --no-cache --subset-size 256 --batch-size 16 \
                    --phase1-epochs 1 --phase2-epochs 1
```

This loads 256 pairs, runs the encoders live, and trains 2 epochs end-to-end.

## Recommended pilot (one-time precompute, then fast training)

```
# 1) Precompute encoder outputs (one shot, run on CUDA for speed):
python -m src.precompute --batch-size 32

# 2) Train projection heads from the cache:
python -m src.train --use-cache
```

## Portability notes (Intel XPU / Mac / CUDA)

- All device handling goes through `torch.device(cfg.train.device)` with
  `--device auto | cpu | mps | cuda | xpu`. No `.cuda()` / `cuda.amp` calls.
- Autocast uses `torch.autocast(device_type=device.type, dtype=torch.bfloat16)`
  on CUDA and XPU. CPU/MPS stays fp32.
- AMPLIFY's `xformers` import is replaced with a weight-compatible stub when
  `xformers` isn't installed. On CUDA the real xformers FFN is used; on
  CPU/MPS/XPU we fall back to standard `scaled_dot_product_attention` inside
  AMPLIFY's attention path automatically.
- Cached encoder outputs (`cache/protein_emb.pt`, `cache/text_emb.pt`) are
  device-neutral float32 tensors.

## Diagnostics

`src/evaluate.py` reports retrieval Recall@{1,5,10} (both directions) and
modality-gap diagnostics every epoch:

- `gap_l2`: L2 distance between the mean text embedding and the mean protein
  embedding (the headline modality-gap number).
- `mean_pos_cos` / `mean_neg_cos`: cosine of paired vs. unpaired embeddings.
- `mean_intra_p_cos`, `mean_intra_t_cos`: within-modality similarity (high
  values indicate one modality has collapsed).
- `alignment_sq` (Wang & Isola): expected squared L2 distance on positive pairs.
- `uniformity_p`, `uniformity_t`: distribution spread within each modality.
