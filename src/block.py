"""Recurrent mixer, pre-normalized residual block, and sequence backbone.

The default second-order readout uses two key projections because
qᵀ Ω q vanishes for antisymmetric Ω. A per-head gate scales this readout.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .allocation import allocation_geometry_loss, readside_harm_loss
from .attention import AttentionMixer
from .config import Step2Config
from .effective import effective_read_aux
from .scan import scan, scan_no_replay
from .transitions import Transition, softplus_inv
from .value_side import centred_values, rho_bias


def _keep(t):
    """Scan inputs are fp32 (autocast-safe); an fp64 model stays fp64 so the
    identity tests can run the whole block in double precision."""
    return t if t.dtype == torch.float64 else t.float()


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Step2Mixer(nn.Module):
    def __init__(self, cfg: Step2Config):
        super().__init__()
        if cfg.scan_impl == "cloud":
            from .cloud import cloud_env
            cloud_env()          # profile + opt-in TF32, once per mixer
        d, H, n, P = cfg.d_model, cfg.n_heads, cfg.key_dim, cfg.head_dim
        self.cfg = cfg
        self.H, self.n, self.P = H, n, P
        self.short_conv = None
        if cfg.short_conv:
            kk = cfg.short_conv
            self.short_conv = nn.Conv1d(d, d, kk, groups=d, padding=kk - 1,
                                        bias=False)
            with torch.no_grad():
                self.short_conv.weight.zero_()
                self.short_conv.weight[:, 0, -1] = 1.0           # current token
                self.short_conv.weight[:, 0, :-1] = 0.5 / (kk - 1)  # previous
        self.out_gate = (nn.Linear(d, H * P * (2 if cfg.use_degree2 else 1))
                         if cfg.out_gate else None)
        self.q_proj = nn.Linear(d, H * n, bias=False)
        self.k_proj = nn.Linear(d, H * n, bias=False)
        self.v_proj = nn.Linear(d, H * P, bias=False)
        if cfg.use_degree2:
            if cfg.deg2_mode == "overwrite":
                if cfg.overwrite_q == "learned":
                    self.q2_proj = nn.Linear(d, H * n, bias=False)
                if cfg.overwrite_b == "learned":
                    self.b_proj = nn.Linear(d, H * P, bias=False)
            elif cfg.deg2_mode == "overwrite_frame":
                # remaining-K query r_query. Learned q2_proj is copied from
                # q_proj so the arm starts as the tied q^{⊙2} overwrite read
                # and can specialize q⊙r in training.
                if cfg.frame_r == "learned":
                    self.q2_proj = nn.Linear(d, H * n, bias=False)
                    with torch.no_grad():
                        self.q2_proj.weight.copy_(self.q_proj.weight)
                if cfg.frame_b == "learned":
                    self.b_proj = nn.Linear(d, H * P, bias=False)
            elif cfg.deg2_mode == "sym2k":
                # one symmetric K-query + a V-side read vector for Λ²V
                self.q2_proj = nn.Linear(d, H * n, bias=False)
                self.b_proj = nn.Linear(d, H * P, bias=False)
            else:
                self.qa_proj = nn.Linear(d, H * n, bias=False)
                self.qb_proj = nn.Linear(d, H * n, bias=False)
            self.gate2 = nn.Parameter(torch.full((H,), float(cfg.gate2_init)))
            if cfg.freeze_gate2:
                self.gate2.requires_grad_(False)
        self.delta_proj = nn.Linear(d, H)
        nn.init.constant_(self.delta_proj.bias, softplus_inv(1.0))
        self._read_targets = None      # set by Backbone.set_read_targets
        self.trunk = nn.Linear(d, cfg.gen_width)
        beta_bias = cfg.beta_init_bias
        if beta_bias is None:                 # published init: β ≈ 0.5
            beta_bias = 0.0 if cfg.family == "gdn2" else math.log(0.25 / 0.75)
        self.transition = Transition(cfg.gen_width, H, n, cfg.family,
                                     beta_bias=beta_bias,
                                     decay_timescales=cfg.decay_timescales)
        if cfg.family == "gdn2":
            # paper write gate w_t ∈ (0,1)^P; applied as z = w⊙v before the scan
            self.write_gate = nn.Linear(cfg.gen_width, H * P)
            with torch.no_grad():
                self.write_gate.bias.fill_(cfg.write_gate_init_bias)
        self.rho_proj = None
        if cfg.centred_write or cfg.value_decay:
            # Built without consuming the global RNG, so every parameter the
            # arm shares with the baseline gets the baseline's init.
            rng = torch.get_rng_state()
            self.rho_proj = nn.Linear(d, H * P)
            torch.set_rng_state(rng)
            with torch.no_grad():
                self.rho_proj.weight.zero_()
                self.rho_proj.bias.copy_(
                    rho_bias(P, cfg.rho_timescales).repeat(H))
            if cfg.centred_write:
                self.centre_gain = nn.Parameter(torch.zeros(H, P))
        width = H * P * (2 if cfg.use_degree2 else 1)
        if cfg.use_degree2 and cfg.split_norms:
            self.y_norm = RMSNorm(H * P)
            self.y2_norm = RMSNorm(H * P)
        else:
            self.y_norm = RMSNorm(width)
        self.out_proj = nn.Linear(width, d, bias=False)

    def _heads(self, t, d_last):
        """[B, L, H*d] -> [B*H, L, d]"""
        B, L, _ = t.shape
        return t.view(B, L, self.H, d_last).permute(0, 2, 1, 3).reshape(
            B * self.H, L, d_last)

    def forward(self, x):
        self._alloc_loss = None
        self._alloc_stats = {}
        B, L, _ = x.shape
        H, n, P = self.H, self.n, self.P
        if self.short_conv is not None:
            # causal: left-padded by k-1, keep the first L outputs
            x = self.short_conv(x.transpose(1, 2))[..., :L].transpose(1, 2)
        k = self.k_proj(x).view(B, L, H, n)
        k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        delta = F.softplus(self.delta_proj(x))
        g = F.silu(self.trunk(x))
        log_alpha, w, r = self.transition(g, k, delta)
        v = self.v_proj(x).view(B, L, H, P)
        if self.cfg.family == "gdn2":
            v = v * torch.sigmoid(self.write_gate(g)).view(B, L, H, P)
        log_rho = None
        if self.rho_proj is not None:
            u = self.rho_proj(x).view(B, L, H, P)
            if self.cfg.centred_write:
                v = centred_values(
                    u, v, self.centre_gain,
                    impl={"reference": "reference",
                          "chunked": "prefix"}.get(self.cfg.scan_impl, "auto"))
            if self.cfg.value_decay:
                log_rho = F.logsigmoid(u)
        if (self.training and self.cfg.alloc_mode == "pairwise"
                and self.cfg.alloc_weight > 0):
            self._alloc_loss, self._alloc_stats = allocation_geometry_loss(
                k, v, chunk=self.cfg.alloc_chunk or self.cfg.chunk,
                target=self.cfg.alloc_target, form=self.cfg.alloc_form)

        def kquery(t):
            """Every vector that indexes the key space is treated like k:
            L2-normalized per head under norm_q (DeltaNet), else the legacy
            n^-1/2 scaling. Applies to q, q2, r_query, qa, qb alike."""
            if not self.cfg.norm_q:
                return t * n ** -0.5
            th = t.view(B, L, H, n)
            return (th / th.norm(dim=-1, keepdim=True).clamp_min(1e-3)
                    ).reshape(B, L, H * n)

        q = kquery(self.q_proj(x))
        if (self.training and self.cfg.alloc_mode == "readside"
                and self.cfg.alloc_weight > 0):
            self._alloc_loss, self._alloc_stats = readside_harm_loss(
                q.view(B, L, H, n), k, v,
                chunk=self.cfg.alloc_chunk or self.cfg.chunk,
                query_offset=self.cfg.alloc_query_offset,
                relative=self.cfg.alloc_relative)
        mode = self.cfg.deg2_mode if self.cfg.use_degree2 else None
        if mode == "overwrite":
            q2 = (kquery(self.q2_proj(x))
                  if self.cfg.overwrite_q == "learned" else q)
            bv = (self.b_proj(x) * P ** -0.5
                  if self.cfg.overwrite_b == "learned" else None)
        elif mode == "overwrite_frame":
            r_query = (kquery(self.q2_proj(x))
                       if self.cfg.frame_r == "learned" else q)
            bv = (self.b_proj(x) * P ** -0.5
                  if self.cfg.frame_b == "learned" else None)
        elif mode == "sym2k":
            q2 = kquery(self.q2_proj(x))
            bv = self.b_proj(x) * P ** -0.5
        elif self.cfg.use_degree2:
            qa = kquery(self.qa_proj(x))
            qb = kquery(self.qb_proj(x))

        fold = self._heads

        def fold4(t):
            return t.permute(0, 2, 1, 3).reshape(B * H, L, -1)

        with torch.autocast(x.device.type, enabled=False):
            head_args = (
                fold4(_keep(log_alpha)),
                None if w is None else fold4(_keep(w)),
                None if r is None else fold4(_keep(r)),
                fold4(_keep(k)),
                fold(_keep(v.reshape(B, L, H * P)), P),
                fold(_keep(q), n))
            if (self.training and self.cfg.alloc_mode == "effective"
                    and self.cfg.alloc_weight > 0
                    and self._read_targets is not None):
                # transported-read loss on the exact tensors the scan sees
                self._alloc_loss, self._alloc_stats = effective_read_aux(
                    head_args, self._read_targets, B, H,
                    self.cfg.alloc_chunk or 32, self.cfg.alloc_tau,
                    self.cfg.alloc_eff_form)
            if self.cfg.scan_impl == "no_replay" and mode == "lambda2k":
                y1, y2, _ = scan_no_replay(
                    *head_args, fold(_keep(qa), n), fold(_keep(qb), n),
                    chunk=self.cfg.chunk, return_state=False)
            elif mode == "overwrite":
                from .scan_ow import scan_ow
                y1, y2, _ = scan_ow(
                    *head_args,
                    fold(q2.float(), n),
                    None if bv is None else fold(bv.float(), P),
                    impl=("chunked" if self.cfg.scan_impl == "matmul"
                          else self.cfg.scan_impl),
                    chunk=self.cfg.chunk,
                    use_checkpoint=self.cfg.use_checkpoint and self.training,
                    weight=self.cfg.overwrite_weight)
            elif mode == "overwrite_frame":
                from .scan_ow_frame import scan_ow_frame
                y1, y2, _ = scan_ow_frame(
                    *head_args,
                    fold(r_query.float(), n),
                    None if bv is None else fold(bv.float(), P),
                    impl=("chunked" if self.cfg.scan_impl == "matmul"
                          else self.cfg.scan_impl),
                    chunk=self.cfg.chunk,
                    use_checkpoint=self.cfg.use_checkpoint and self.training,
                    weight=self.cfg.overwrite_weight)
            elif mode == "sym2k":
                from .scan_sv import scan_sv
                y1, y2, _ = scan_sv(
                    *head_args, fold(q2.float(), n), fold(bv.float(), P),
                    impl=("chunked" if self.cfg.scan_impl == "matmul"
                          else self.cfg.scan_impl),
                    chunk=self.cfg.chunk,
                    use_checkpoint=self.cfg.use_checkpoint and self.training)
            else:
                impl = self.cfg.scan_impl
                use_ckpt = self.cfg.use_checkpoint and self.training
                if impl == "cloud":
                    # same fused Triton Phase A as impl="fused"; the cloud
                    # profile (src/cloud.py) is applied once in __init__ and
                    # rematerialization is off — memory is not the constraint
                    impl, use_ckpt = "fused", False
                y1, y2, _ = scan(
                    *head_args,
                    fold(_keep(qa), n) if self.cfg.use_degree2 else None,
                    fold(_keep(qb), n) if self.cfg.use_degree2 else None,
                    impl=impl, chunk=self.cfg.chunk,
                    use_checkpoint=use_ckpt,
                    use_compile=self.cfg.compile_scan,
                    log_rho=None if log_rho is None else fold4(_keep(log_rho)))

        def unfold(t):
            return t.view(B, H, L, P).permute(0, 2, 1, 3)

        y1 = unfold(y1)
        if self.cfg.use_degree2 and self.cfg.split_norms:
            # Norm each half separately and gate AFTER the y2 norm: y2's raw
            # O(L²) magnitude is normalized away instead of dominating a shared
            # RMS, and gate2 scales unit-scale features (clean LayerScale).
            y1n = self.y_norm(y1.reshape(B, L, -1).to(x.dtype))
            y2n = self.y2_norm(unfold(y2).reshape(B, L, -1).to(x.dtype))
            y2n = (y2n.view(B, L, H, P)
                   * self.gate2.view(1, 1, H, 1)).reshape(B, L, -1)
            yn = torch.cat([y1n, y2n], dim=-1)
            if self.out_gate is not None:
                yn = yn * F.silu(self.out_gate(x))
            return self.out_proj(yn)
        if self.cfg.use_degree2:
            y2 = unfold(y2) * self.gate2.view(1, 1, H, 1)
            y = torch.cat([y1, y2], dim=-1).reshape(B, L, 2 * H * P)
        else:
            y = y1.reshape(B, L, H * P)
        yn = self.y_norm(y.to(x.dtype))
        if self.out_gate is not None:
            yn = yn * F.silu(self.out_gate(x))
        return self.out_proj(yn)


class Block(nn.Module):
    def __init__(self, cfg: Step2Config):
        super().__init__()
        d = cfg.d_model
        self.norm1 = RMSNorm(d)
        self.mixer = (AttentionMixer(cfg) if cfg.family == "attention"
                      else Step2Mixer(cfg))
        self.norm2 = RMSNorm(d)
        h = cfg.ffn_hidden or cfg.ffn_mult * d
        self.ffn = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class Backbone(nn.Module):
    def __init__(self, cfg: Step2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        if cfg.vocab is not None:
            self.embed = nn.Embedding(cfg.vocab, d)
        else:
            self.embed = nn.Linear(cfg.input_dim, d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, cfg.out_dim)

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm_f(h))

    def set_read_targets(self, targets):
        """Per-batch read-side supervision (lm_tasks.mqar_read_targets) for
        alloc_mode='effective'; None disables the term for the batch."""
        for block in self.blocks:
            if hasattr(block.mixer, "_read_targets"):
                block.mixer._read_targets = targets

    def auxiliary_loss(self):
        losses = [block.mixer._alloc_loss for block in self.blocks
                  if getattr(block.mixer, "_alloc_loss", None) is not None]
        if not losses:
            return next(self.parameters()).new_zeros(())
        return torch.stack(losses).mean()

    def auxiliary_metrics(self):
        rows = [block.mixer._alloc_stats for block in self.blocks
                if getattr(block.mixer, "_alloc_stats", None)]
        if not rows:
            return {}
        keys = rows[0].keys()
        return {key: torch.stack([row[key] for row in rows]).mean()
                for key in keys}


def param_groups(model, weight_decay=0.01):
    """Weight decay on matrices only; biases, norms, and gate2 undecayed."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]
