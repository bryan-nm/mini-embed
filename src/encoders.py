"""Load and run the two frozen encoders.

BioLinkBERT-base: standard HuggingFace BertModel; we use the [CLS] hidden state.
SaAMPLIFY_120M: custom AMPLIFY model loaded via trust_remote_code; we mean-pool the
final hidden state over non-pad/non-special positions.

The AMPLIFY source imports `xformers.ops` at module top. On non-CUDA hosts (Mac/CPU,
Intel XPU) xformers is typically unavailable, so we install a stub before loading.
The stubbed SwiGLU is weight-compatible with `xformers.ops.SwiGLU(_pack_weights=True)`
(parameters `w12` and `w3`), which is how AMPLIFY constructs its FFN.
"""
from __future__ import annotations

import sys
import types
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def install_xformers_stub_if_missing() -> bool:
    """Returns True if a stub was installed (xformers was not importable)."""
    try:
        import xformers  # noqa: F401
        import xformers.ops  # noqa: F401
        return False
    except Exception:
        pass

    class _StubSwiGLU(nn.Module):
        def __init__(self, in_features, hidden_features, out_features, bias=False):
            super().__init__()
            self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
            self.w3 = nn.Linear(hidden_features, out_features, bias=bias)

        def forward(self, x):
            x12 = self.w12(x)
            x1, x2 = x12.chunk(2, dim=-1)
            return self.w3(F.silu(x1) * x2)

    def _stub_mea(*args, **kwargs):
        raise RuntimeError(
            "xformers.memory_efficient_attention was called, but xformers is not installed. "
            "On non-CUDA devices the AMPLIFY model should use the scaled_dot_product_attention path."
        )

    xf = types.ModuleType("xformers")
    xf_ops = types.ModuleType("xformers.ops")
    xf_ops.SwiGLU = _StubSwiGLU
    xf_ops.memory_efficient_attention = _stub_mea
    xf.ops = xf_ops
    sys.modules["xformers"] = xf
    sys.modules["xformers.ops"] = xf_ops
    return True


# ---------------------------------------------------------------------------
# Text encoder (BioLinkBERT-base)
# ---------------------------------------------------------------------------
def load_text_encoder(path: str, device: torch.device):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


@torch.no_grad()
def encode_text_batch(
    model, tokenizer, texts: List[str], device: torch.device, max_len: int
) -> torch.Tensor:
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).to(device)
    out = model(**enc)
    # [CLS] pooling: first token of last_hidden_state
    return out.last_hidden_state[:, 0]  # [B, 768]


# ---------------------------------------------------------------------------
# Protein encoder (SaAMPLIFY)
# ---------------------------------------------------------------------------
def load_protein_encoder(path: str, device: torch.device):
    install_xformers_stub_if_missing()
    import sys as _sys
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().to(device)

    # AMPLIFY stores its RoPE cache as a plain attribute (not a registered
    # buffer), which transformers' meta-tensor loader leaves on the meta device.
    # Re-materialize it from the module's own precompute_freqs_cis().
    amp_mod = _sys.modules[type(model).__module__]
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    model.freqs_cis = amp_mod.precompute_freqs_cis(head_dim, model.config.max_length).to(device)

    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _amplify_additive_mask(pad_mask_1_0: torch.Tensor) -> torch.Tensor:
    """Convert HF-style 1/0 mask -> AMPLIFY-style additive mask (0 / -inf)."""
    am = torch.zeros_like(pad_mask_1_0, dtype=torch.float)
    am = am.masked_fill(pad_mask_1_0 == 0, float("-inf"))
    return am


@torch.no_grad()
def encode_protein_batch(
    model, tokenizer, seqs: List[str], device: torch.device, max_len: int
) -> torch.Tensor:
    enc = tokenizer(
        seqs,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    pad_mask = enc["attention_mask"].to(device)              # 1=real, 0=pad
    additive_mask = _amplify_additive_mask(pad_mask)

    out = model(
        input_ids=input_ids,
        attention_mask=additive_mask,
        output_hidden_states=True,
    )
    last = out.hidden_states[-1]                              # [B, L, 640]
    if getattr(model.config, "layer_norm_before_last_layer", False):
        last = model.layer_norm_2(last)

    mask = pad_mask.unsqueeze(-1).to(last.dtype)              # [B, L, 1]
    summed = (last * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom                                     # [B, 640]
