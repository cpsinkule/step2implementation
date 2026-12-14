"""Causal softmax attention with rotary embeddings for the baseline model."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope(x, base=10000.0):
    """Rotary embedding, split-half convention. x [B, H, L, Dh], Dh even."""
    Dh = x.shape[-1]
    L = x.shape[-2]
    half = Dh // 2
    freq = base ** (-torch.arange(half, dtype=torch.float32, device=x.device) / half)
    ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * freq
    cos, sin = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class AttentionMixer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, H, Dh = cfg.d_model, cfg.n_heads, cfg.head_dim
        self.H, self.Dh = H, Dh
        self.q_proj = nn.Linear(d, H * Dh, bias=False)
        self.k_proj = nn.Linear(d, H * Dh, bias=False)
        self.v_proj = nn.Linear(d, H * Dh, bias=False)
        self.out_proj = nn.Linear(H * Dh, d, bias=False)

    def forward(self, x):
        B, L, _ = x.shape
        shape = (B, L, self.H, self.Dh)
        q = rope(self.q_proj(x).view(shape).transpose(1, 2))
        k = rope(self.k_proj(x).view(shape).transpose(1, 2))
        v = self.v_proj(x).view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(y.transpose(1, 2).reshape(B, L, self.H * self.Dh))
