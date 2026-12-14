"""Transition generators for the factored family G = (I + w rᵀ) diag(alpha).

    G x = (I + w rᵀ)(α ⊙ x)

Initialization and transition families
- LAM_BIAS: softplus bias so decay exp(-Δ·softplus(z)) ≈ 0.95 at Δ ≈ 1 at init.
- Families:
  "mamba2" — diagonal selective decay (w = r = None);
  "gdn"    — Gated DeltaNet: w = −βk, r = k, β = 2σ(·) ∈ (0, 2);
  "gdn2"   — Gated Delta Rule-2 (paper eq. 10, our S = S_paperᵀ):
             erase b ∈ (0,1)^n, w = −k, r = b⊙k so
             S ← S D (I − (b⊙k) kᵀ) + (write⊙v) kᵀ.
             The value write gate lives in the mixer (d_v = P), not here.
             beta_bias inits the erase-gate logits (default −4 → b≈0.018,
             near-pure decay); there is no extra scalar β.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def softplus_inv(y):
    return math.log(math.expm1(y))


LAM_BIAS = softplus_inv(0.05)
BETA_BIAS = -4.0

OUTS = {"mamba2": lambda n: n, "gdn": lambda n: n + 1, "gdn2": lambda n: 2 * n}


class Transition(nn.Module):
    def __init__(self, gen_width, n_heads, key_dim, family,
                 beta_bias=BETA_BIAS, decay_timescales=None):
        super().__init__()
        self.n_heads, self.n, self.family = n_heads, key_dim, family
        self.outs = OUTS[family](key_dim)
        self.head = nn.Linear(gen_width, n_heads * self.outs)
        n = key_dim
        if decay_timescales is None:
            lam_bias = torch.full((n,), LAM_BIAS)
        else:
            lo, hi = decay_timescales
            ts = torch.logspace(math.log10(lo), math.log10(hi), n)
            lam_bias = torch.log(torch.expm1(1.0 / ts))  # softplus_inv(rate)
        with torch.no_grad():
            for h in range(n_heads):
                base = h * self.outs
                self.head.bias[base:base + n] = lam_bias
                if family == "gdn":
                    self.head.bias[base + n:base + n + 1] = beta_bias
                elif family == "gdn2":
                    self.head.bias[base + n:base + 2 * n] = beta_bias  # erase b

    def forward(self, g, k, delta):
        """g [B,L,gw]; k [B,L,H,n] unit keys; delta [B,L,H] -> per-head factored G.

        Returns (log_alpha, w, r), each [B, L, H, n] (w = r = None for mamba2).
        """
        B, L, _ = g.shape
        n = self.n
        z = self.head(g).view(B, L, self.n_heads, self.outs)
        log_alpha = -delta.unsqueeze(-1) * F.softplus(z[..., :n])
        if self.family == "mamba2":
            return log_alpha, None, None
        if self.family == "gdn":
            beta = 2.0 * torch.sigmoid(z[..., n:n + 1])
            return log_alpha, -beta * k, k
        b = torch.sigmoid(z[..., n:2 * n])                  # erase gate
        return log_alpha, -k, b * k
