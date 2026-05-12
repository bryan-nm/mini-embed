"""SwissProtCLAP loading + splits + datasets for cached and live modes."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class Pair:
    uid: str
    protein: str
    text: str


def load_pairs(protein_file: str, text_file: str, subset_size: int = 0) -> List[Pair]:
    """Files alternate ID / content lines. Both files share the same row order."""
    with open(protein_file) as fp:
        prot_lines = [ln.rstrip("\n") for ln in fp]
    with open(text_file) as ft:
        text_lines = [ln.rstrip("\n") for ln in ft]

    if len(prot_lines) != len(text_lines):
        raise ValueError(f"Length mismatch: {len(prot_lines)} vs {len(text_lines)}")
    if len(prot_lines) % 2 != 0:
        raise ValueError("Expected even line count (ID, sequence, ID, sequence, ...)")

    pairs: List[Pair] = []
    for i in range(0, len(prot_lines), 2):
        pid = prot_lines[i]
        tid = text_lines[i]
        if pid != tid:
            raise ValueError(f"ID mismatch at row {i}: {pid!r} vs {tid!r}")
        pairs.append(Pair(uid=pid, protein=prot_lines[i + 1], text=text_lines[i + 1]))

    if subset_size > 0:
        pairs = pairs[:subset_size]
    return pairs


def make_splits(n: int, ratios: Sequence[float], seed: int) -> dict:
    """Return {'train': [...], 'val': [...], 'test': [...]} of indices."""
    assert abs(sum(ratios) - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    return {
        "train": perm[:n_train].tolist(),
        "val": perm[n_train : n_train + n_val].tolist(),
        "test": perm[n_train + n_val :].tolist(),
    }


def save_splits(splits: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f)


def load_splits(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


class CachedPairsDataset(Dataset):
    """Reads precomputed pooled encoder outputs from disk."""

    def __init__(self, cache_dir: str, indices: Sequence[int]):
        cache = Path(cache_dir)
        self.protein_emb = torch.load(cache / "protein_emb.pt", map_location="cpu")  # [N, 640]
        self.text_emb = torch.load(cache / "text_emb.pt", map_location="cpu")        # [N, 768]
        if self.protein_emb.shape[0] != self.text_emb.shape[0]:
            raise ValueError("Cache row mismatch between protein and text embeddings")
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        return {
            "protein_h": self.protein_emb[idx],
            "text_h": self.text_emb[idx],
            "idx": idx,
        }


class RawPairsDataset(Dataset):
    """Returns raw strings; encoders run live in the train loop (use_cache=False)."""

    def __init__(self, pairs: List[Pair], indices: Sequence[int]):
        self.pairs = pairs
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        p = self.pairs[idx]
        return {"protein": p.protein, "text": p.text, "idx": idx}


def raw_collate(batch):
    return {
        "protein": [b["protein"] for b in batch],
        "text": [b["text"] for b in batch],
        "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }


def cached_collate(batch):
    return {
        "protein_h": torch.stack([b["protein_h"] for b in batch]),
        "text_h": torch.stack([b["text_h"] for b in batch]),
        "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
    }
