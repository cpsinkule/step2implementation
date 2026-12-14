"""Step-2 scan for the (K⊗V) ⊕ (Sym²K ⊗ Λ²V) recurrence ("wedge-in-values").

Per head (heads folded into batch), with state S1 [B, P, n] as in scan.py and
Xi [B, P, P, n, n] — antisymmetric in the value pair (p, p'), symmetric in the
key pair (i, j). Closed form: Xi_t = ¼ Σ_{r<s≤t} (v_r ∧ v_s) ⊗ (k̃_r ∨ k̃_s)
with k̃ the keys transported to time t (V is inert under Id_V ⊗ G, so the
value-pair axes never rotate).

    S1_t = G_t S1_{t-1} + v_t ⊗ k_t
    Xi_t = Sym²G_t(Xi_{t-1}) + ¼ (A ∨ k_t),   A = (G_t S1_{t-1}) ∧_V v_t
    y1_t = S1_t q_t                                    [B, P]
    y2_t[p] = Σ_{p'} bv_t[p'] · (q2_tᵀ Xi_t[p,p'] q2_t)   [B, P]

One symmetric K-query q2 (qᵀΞq is nonzero here — the Λ²K channel that would
vanish is exactly the one this model discards) and a V-side read vector bv.
The Sym²K⊗Λ²V channel is an isotypic summand of Λ²(V⊗K) preserved by the
transition, so the chunked scan's group law is exactly associative; the
cross-chunk wedge factors through summed states via algebra.pair_cross.

Implementations: scan_sv_reference (sequential oracle), scan_sv_chunked
(3-phase), and fused Phase A (src/fused_sv.py) via impl="fused". There is no
matmul/WY form; impl="matmul" remaps to chunked. The dense state is P times as large as
the Λ²K channel, so keep head_dim small for long runs.
"""
import torch
from torch.utils.checkpoint import checkpoint

from .algebra import apply_G, apply_sym2, pair_cross, wedge_v


def _read_xi(Xi, q2, bv, P):
    """y2[p] = Σ_{p'} bv[p'] q2ᵀ Xi[p,p'] q2 for flattened Xi [..., P·P, n, n]."""
    Xq = (Xi * q2.unsqueeze(-2).unsqueeze(-2)).sum(-1)      # [..., P·P, n]
    qXq = (Xq * q2.unsqueeze(-2)).sum(-1)                   # [..., P·P]
    qXq = qXq.reshape(*qXq.shape[:-1], P, P)
    return (qXq * bv.unsqueeze(-2)).sum(-1)                 # [..., P]


def _zeros_sv(B, P, n, like):
    S1 = torch.zeros(B, P, n, dtype=like.dtype, device=like.device)
    Xi = torch.zeros(B, P * P, n, n, dtype=like.dtype, device=like.device)
    return S1, Xi


def scan_sv_reference(log_alpha, w, r, k, v, q, q2, bv, state0=None):
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    alpha = torch.exp(log_alpha)
    S1, Xi = _zeros_sv(B, P, n, alpha) if state0 is None else state0
    y1s, y2s = [], []
    for t in range(L):
        at = alpha[:, t]
        wt = None if w is None else w[:, t]
        rt = None if r is None else r[:, t]
        GS1 = apply_G(at, wt, rt, S1)
        A = wedge_v(GS1, v[:, t]).reshape(B, P * P, n)
        T = A.unsqueeze(-1) * k[:, t].unsqueeze(-2).unsqueeze(-2)
        Xi = apply_sym2(at, wt, rt, Xi) + 0.25 * (T + T.transpose(-1, -2))
        S1 = GS1 + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
        y1s.append((S1 * q[:, t].unsqueeze(-2)).sum(-1))
        y2s.append(_read_xi(Xi, q2[:, t], bv[:, t], P))
    return torch.stack(y1s, 1), torch.stack(y2s, 1), (S1, Xi)


def _phase_a_sv(alpha, w, r, k, v, q, q2, bv):
    """Chunk summaries + per-position pullbacks. Leading dims [B, NC, C, ·].

    As in scan._phase_a_d2, the value wedge uses the pre-write Z1
    transported by G_j; sv2q reads the chunk-local Xi2 with the raw q2_j
    (chunk-local frame), while qt2 carries Pᵀq2 back to the chunk start.
    """
    B, NC, C, n = alpha.shape
    P = v.shape[-1]
    diag = w is None
    if diag:
        Pf = torch.ones(B, NC, n, dtype=alpha.dtype, device=alpha.device)
    else:
        Pf = torch.eye(n, dtype=alpha.dtype, device=alpha.device).expand(
            B, NC, n, n).clone()
    Z1 = torch.zeros(B, NC, P, n, dtype=alpha.dtype, device=alpha.device)
    Xi2 = torch.zeros(B, NC, P * P, n, n, dtype=alpha.dtype, device=alpha.device)
    qts, qt2s, z1qs, z1q2s, sv2qs = [], [], [], [], []
    for j in range(C):
        aj = alpha[:, :, j]
        wj = None if diag else w[:, :, j]
        rj = None if diag else r[:, :, j]
        if diag:
            Pf = aj * Pf
        else:
            Pf = aj.unsqueeze(-1) * Pf
            Pf = Pf + wj.unsqueeze(-1) * (rj.unsqueeze(-2) @ Pf)
        GZ1 = apply_G(aj, wj, rj, Z1)
        A = wedge_v(GZ1, v[:, :, j]).reshape(B, NC, P * P, n)
        T = A.unsqueeze(-1) * k[:, :, j].unsqueeze(-2).unsqueeze(-2)
        Xi2 = apply_sym2(aj, wj, rj, Xi2) + 0.25 * (T + T.transpose(-1, -2))
        Z1 = GZ1 + v[:, :, j].unsqueeze(-1) * k[:, :, j].unsqueeze(-2)
        qj, q2j = q[:, :, j], q2[:, :, j]
        if diag:
            qts.append(Pf * qj)
            qt2s.append(Pf * q2j)
        else:
            qts.append((Pf * qj.unsqueeze(-1)).sum(-2))
            qt2s.append((Pf * q2j.unsqueeze(-1)).sum(-2))
        z1qs.append((Z1 * qj.unsqueeze(-2)).sum(-1))
        z1q2s.append((Z1 * q2j.unsqueeze(-2)).sum(-1))
        sv2qs.append(_read_xi(Xi2, q2j, bv[:, :, j], P))

    def stack2(xs):
        return torch.stack(xs, dim=2)

    return (stack2(qts), stack2(qt2s), stack2(z1qs), stack2(z1q2s),
            stack2(sv2qs), Pf, Z1, Xi2)


_FUSED_SV_FALLBACK_WARNED = False


def scan_sv_chunked(log_alpha, w, r, k, v, q, q2, bv, state0=None,
                    chunk=64, use_checkpoint=False, phase_a="eager"):
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    if L % chunk != 0:
        raise ValueError(f"L={L} not divisible by chunk={chunk}")
    NC, C = L // chunk, chunk
    diag = w is None

    def rs(x, d):
        return None if x is None else x.reshape(B, NC, C, d)

    alpha = torch.exp(log_alpha).reshape(B, NC, C, n)
    args = (alpha, rs(w, n), rs(r, n), rs(k, n), rs(v, P), rs(q, n),
            rs(q2, n), rs(bv, P))
    fused = False
    if phase_a == "fused":
        from .fused_sv import fused_sv_supported, phase_a_sv_fused
        fused = fused_sv_supported(w, r, alpha)
        if fused:
            diag = False        # fused always returns a dense chunk operator
        else:
            global _FUSED_SV_FALLBACK_WARNED
            if not _FUSED_SV_FALLBACK_WARNED:
                import sys
                print("[scan_sv] fused phase A unsupported for this call "
                      "(needs CUDA and key_dim=16) — falling back to eager",
                      file=sys.stderr)
                _FUSED_SV_FALLBACK_WARNED = True
    if fused:
        outs = phase_a_sv_fused(*args)
    else:
        needs_grad = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad for t in args)
        if use_checkpoint and needs_grad:
            outs = checkpoint(_phase_a_sv, *args, use_reentrant=False,
                              preserve_rng_state=False)
        else:
            outs = _phase_a_sv(*args)
    qt, qt2, z1q, z1q2, sv2q, Pc, Z1c, Xi2c = outs

    # Phase B: chunk-start states via the group action, sequential over NC.
    # The chunk-start Xi readout (Phase C's y2a) is folded INTO this loop so
    # chunk-start Xi states are consumed as produced, never stacked — stacking
    # all NC of them is O(B·NC·P²·n²) and OOMs long-length evals.
    bv_rs = bv.reshape(B, NC, C, P)
    Qj = qt2.unsqueeze(-1) * qt2.unsqueeze(-2)              # [B, NC, C, n, n]
    S1, Xi = _zeros_sv(B, P, n, alpha) if state0 is None else state0
    starts_k, y2as = [], []
    for c in range(NC):
        starts_k.append(S1)
        ya = torch.einsum("bxnm,bjnm->bjx", Xi, Qj[:, c]).reshape(B, C, P, P)
        y2as.append(torch.einsum("bjpq,bjq->bjp", ya, bv_rs[:, c]))
        if diag:
            pc = Pc[:, c]
            PS1 = pc.unsqueeze(-2) * S1
            PXi = Xi * (pc.unsqueeze(-1) * pc.unsqueeze(-2)).unsqueeze(-3)
        else:
            Gc = Pc[:, c]
            PS1 = S1 @ Gc.transpose(-1, -2)
            PXi = Gc.unsqueeze(-3) @ Xi @ Gc.transpose(-1, -2).unsqueeze(-3)
            # dense conjugation is the only symmetry-drift source: reproject
            # onto sym-K and antisym-V
            PXi = 0.5 * (PXi + PXi.transpose(-1, -2))
            PXi = PXi.reshape(B, P, P, n, n)
            PXi = 0.5 * (PXi - PXi.transpose(1, 2))
            PXi = PXi.reshape(B, P * P, n, n)
        cross = pair_cross(PS1, Z1c[:, c]).reshape(B, P * P, n, n)
        Xi = PXi + Xi2c[:, c] + 0.25 * cross
        S1 = PS1 + Z1c[:, c]

    st_k = torch.stack(starts_k, dim=1)                     # [B, NC, P, n]

    # Phase C: batched einsums; per-position Xi never exists.
    y1 = torch.einsum("bcpn,bcjn->bcjp", st_k, qt) + z1q
    y2a = torch.stack(y2as, dim=1)                          # [B, NC, C, P]
    # cross pairs (r before the chunk, s inside it): ½[a·(z·b) − (a·b)·z]
    ka2 = torch.einsum("bcpn,bcjn->bcjp", st_k, qt2)
    s1 = (z1q2 * bv_rs).sum(-1, keepdim=True)
    kab = (ka2 * bv_rs).sum(-1, keepdim=True)
    y2c = 0.5 * (ka2 * s1 - kab * z1q2)
    y2 = (y2a + sv2q + y2c).reshape(B, L, P)
    return y1.reshape(B, L, P), y2, (S1, Xi)


def scan_sv(log_alpha, w, r, k, v, q, q2, bv, state0=None, impl="chunked",
            chunk=64, use_checkpoint=False):
    if impl == "reference":
        return scan_sv_reference(log_alpha, w, r, k, v, q, q2, bv, state0)
    if impl == "fused":
        return scan_sv_chunked(log_alpha, w, r, k, v, q, q2, bv, state0,
                               chunk=chunk, use_checkpoint=use_checkpoint,
                               phase_a="fused")
    # "matmul" has no Sym²K⊗Λ²V form yet — chunked handles all families
    return scan_sv_chunked(log_alpha, w, r, k, v, q, q2, bv, state0,
                           chunk=chunk, use_checkpoint=use_checkpoint)
