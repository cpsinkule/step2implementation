"""Overwrite-residue scan on the Sym²K ⊗ Λ²V channel.

Sibling of scan_sv: same state layout Ξ [B, P·P, n, n], but the grade-2
write is the pre-delta version residue, not the generic pairwise log-signature.

    S^{dec} = S_{t-1} D_t                         (decay only)
    u_t     = S^{dec} k_t                         (value at the write address)
    S_t     = G_t S_{t-1} + v_t ⊗ k_t
    Ξ_t     = Sym²G_t(Ξ_{t-1}) + λ_t (u_t ∧ v_t) ⊗ k_t^{⊗2}
    y¹_t    = S_t q_t
    y²_t    = (q2_tᵀ Ξ_t q2_t) b_t                (b = y¹ by default)

k^{⊗2} := kkᵀ. λ is 1 ("ones") or β(rᵀk) ("beta_r") — the latter is the
fractional attenuation of the k-direction, not ||β S^{dec} r||.

A complete rewrite at the same address (G = I − kkᵀ) removes the
old residue because Gk = 0. The overwrite increment uses the state
before the rank-one update. Its exclusive prefix differs from the
inclusive prefix for the output query.

    probe[s]  = P_{s-1←0}^T (D_s k_s)     exclusive of G_s
    φ_{j,s}   = q_jᵀ P_{j←s} k_s          after the increment at s
                                              (includes G_j … G_{s+1}, not G_s)

Fused Phase A is src/fused_ow.py (impl="fused"). matmul has no overwrite
form and remaps to chunked. Do not stack chunk-start Ξ: when b = y¹,
compute y¹ first while Ξ_0 is resident, then contract.

The q⊙r mixed readout (transient repair frame) is src/scan_ow_frame.py;
this module stays the tied q^{⊙2} special case.
"""
import torch
from torch.utils.checkpoint import checkpoint

from .algebra import apply_G, apply_sym2, overwrite_inc, overwrite_lambda


def _read_xi(Xi, q2, bv, P):
    """y2[p] = Σ_{p'} bv[p'] q2ᵀ Xi[p,p'] q2 for flattened Xi [..., P·P, n, n]."""
    Xq = (Xi * q2.unsqueeze(-2).unsqueeze(-2)).sum(-1)
    qXq = (Xq * q2.unsqueeze(-2)).sum(-1)
    qXq = qXq.reshape(*qXq.shape[:-1], P, P)
    return (qXq * bv.unsqueeze(-2)).sum(-1)


def _contract_q(Xi, q2, P):
    """B = q2ᵀ Ξ q2 ∈ Λ²V, flattened Ξ [..., P·P, n, n] -> [..., P, P]."""
    Xq = (Xi * q2.unsqueeze(-2).unsqueeze(-2)).sum(-1)
    return (Xq * q2.unsqueeze(-2)).sum(-1).reshape(*Xi.shape[:-3], P, P)


def _zeros_ow(B, P, n, like):
    S1 = torch.zeros(B, P, n, dtype=like.dtype, device=like.device)
    Xi = torch.zeros(B, P * P, n, n, dtype=like.dtype, device=like.device)
    return S1, Xi


def _probe_u(S, alpha, k):
    """u = (S D) k, S [..., P, n], alpha/k [..., n] -> [..., P]."""
    return (S * (alpha * k).unsqueeze(-2)).sum(-1)


def scan_ow_reference(log_alpha, w, r, k, v, q, q2=None, bv=None,
                      state0=None, weight="ones"):
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    if q2 is None:
        q2 = q
    alpha = torch.exp(log_alpha)
    S1, Xi = _zeros_ow(B, P, n, alpha) if state0 is None else state0
    y1s, y2s = [], []
    for t in range(L):
        at = alpha[:, t]
        wt = None if w is None else w[:, t]
        rt = None if r is None else r[:, t]
        kt, vt, qt, q2t = k[:, t], v[:, t], q[:, t], q2[:, t]
        lam = overwrite_lambda(wt, rt, kt, weight)
        u = _probe_u(S1, at, kt)
        Xi = apply_sym2(at, wt, rt, Xi) + lam.reshape(B, 1, 1, 1) * overwrite_inc(u, vt, kt)
        S1 = apply_G(at, wt, rt, S1) + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        y1 = (S1 * qt.unsqueeze(-2)).sum(-1)
        b = y1 if bv is None else bv[:, t]
        y1s.append(y1)
        y2s.append(_read_xi(Xi, q2t, b, P))
    return torch.stack(y1s, 1), torch.stack(y2s, 1), (S1, Xi)


def _phase_a_ow(alpha, w, r, k, v, q, q2, weight_flag):
    """Chunk-local summaries + pullbacks. Leading dims [B, NC, C, ·].

    probe[s] uses the exclusive prefix (before G_s). φ[j,s] transports k_s
    by G_j…G_{s+1} (after the increment at s). B_local[j] = q2_jᵀ Ξ2_j q2_j.
    """
    B, NC, C, n = alpha.shape
    P = v.shape[-1]
    diag = w is None
    if diag:
        Pex = torch.ones(B, NC, n, dtype=alpha.dtype, device=alpha.device)
    else:
        Pex = torch.eye(n, dtype=alpha.dtype, device=alpha.device).expand(
            B, NC, n, n).clone()
    Z1 = torch.zeros(B, NC, P, n, dtype=alpha.dtype, device=alpha.device)
    Xi2 = torch.zeros(B, NC, P * P, n, n, dtype=alpha.dtype, device=alpha.device)
    qts, qt2s, z1qs, probes, lams, Blocs = [], [], [], [], [], []
    keys_now = None
    phi_rows = []
    for j in range(C):
        aj = alpha[:, :, j]
        wj = None if diag else w[:, :, j]
        rj = None if diag else r[:, :, j]
        kj, vj, qj, q2j = k[:, :, j], v[:, :, j], q[:, :, j], q2[:, :, j]
        ak = aj * kj
        if diag:
            probes.append(Pex * ak)
            Pex = aj * Pex
        else:
            probes.append((Pex * ak.unsqueeze(-1)).sum(-2))
            Pex = aj.unsqueeze(-1) * Pex
            Pex = Pex + wj.unsqueeze(-1) * (rj.unsqueeze(-2) @ Pex)
        if keys_now is not None:
            keys_now = apply_G(aj, wj, rj, keys_now)
            keys_now = torch.cat([keys_now, kj.unsqueeze(2)], dim=2)
        else:
            keys_now = kj.unsqueeze(2)
        phi_rows.append((keys_now * q2j.unsqueeze(2)).sum(-1))
        lam = overwrite_lambda(wj, rj, kj, weight_flag)
        lams.append(lam)
        u = _probe_u(Z1, aj, kj)
        Xi2 = apply_sym2(aj, wj, rj, Xi2) + lam.reshape(B, NC, 1, 1, 1) * overwrite_inc(u, vj, kj)
        Z1 = apply_G(aj, wj, rj, Z1) + vj.unsqueeze(-1) * kj.unsqueeze(-2)
        if diag:
            qts.append(Pex * qj)
            qt2s.append(Pex * q2j)
        else:
            qts.append((Pex * qj.unsqueeze(-1)).sum(-2))
            qt2s.append((Pex * q2j.unsqueeze(-1)).sum(-2))
        z1qs.append((Z1 * qj.unsqueeze(-2)).sum(-1))
        Blocs.append(_contract_q(Xi2, q2j, P))
    pad = []
    for j, row in enumerate(phi_rows):
        extra = C - (j + 1)
        pad.append(torch.nn.functional.pad(row, (0, extra)) if extra else row)

    def stack2(xs):
        return torch.stack(xs, dim=2)

    # T[p,i,j,n] = Σ_s λ_s v_s[p] kend_s^{⊗2}_{ij} probe_s[n]  (chunk-end
    # frame); s-sliced helper — one einsum OOMs at long-eval dims
    from .fused_ow import _ow_T
    kend, probe, lam = keys_now, stack2(probes), stack2(lams)
    T = _ow_T(lam, v, kend, probe)
    return (stack2(qts), stack2(qt2s), stack2(z1qs), probe, lam,
            stack2(Blocs), torch.stack(pad, dim=2), T, Pex, Z1, Xi2)


def _cross_y2(S0, probe, lam, phi, v, b):
    """y2_cross[j,p] from carried S0. phi is lower-triangular (s≤j)."""
    C = phi.shape[-1]
    u = torch.einsum("bpn,bcn->bcp", S0, probe)             # [B, C, P]
    coef = lam.unsqueeze(-2) * phi.square()
    tril = torch.tril(torch.ones(C, C, dtype=phi.dtype, device=phi.device))
    coef = coef * tril
    bvdot = torch.einsum("bjp,bsp->bjs", b, v)
    budot = torch.einsum("bjp,bsp->bjs", b, u)
    return (torch.einsum("bjs,bsp->bjp", coef * bvdot, u)
            - torch.einsum("bjs,bsp->bjp", coef * budot, v))


def _cross_xi(S0, T, P):
    """Chunk-end CROSS Ξ, flattened [B, P·P, n, n]. T is [B, P, n, n, n]."""
    # CROSS[p,p',i,j] = Σ_n S0[p,n] T[p',i,j,n] − (p ↔ p')
    A = torch.einsum("bpn,bqijn->bpqij", S0, T)
    X = A - A.transpose(1, 2)
    return X.reshape(S0.shape[0], P * P, S0.shape[-1], S0.shape[-1])


_FUSED_OW_FALLBACK_WARNED = False


def _phase_bc_ow(qt, qt2, z1q, probe, lam, Bloc, phi, Tm, Pc, Z1c, Xi2c,
                 v, S1, Xi, flags, bv):
    """Chunk stitch (Phase B/C). flags[0]=diag, flags[1]=use y¹ as b."""
    diag = flags[0] > 0.5
    use_y1 = flags[1] > 0.5
    B, NC, C, _ = qt.shape
    P = v.shape[-1]
    L = NC * C
    v_rs = v.reshape(B, NC, C, P)
    bv_rs = None if use_y1 else bv.reshape(B, NC, C, P)
    y1s, y2s = [], []
    for c in range(NC):
        y1c = torch.einsum("bpn,bcn->bcp", S1, qt[:, c]) + z1q[:, c]
        bc = y1c if bv_rs is None else bv_rs[:, c]
        Qj = qt2[:, c].unsqueeze(-1) * qt2[:, c].unsqueeze(-2)
        ya = torch.einsum("bxnm,bjnm->bjx", Xi, Qj).reshape(B, C, P, P)
        y2_carried = torch.einsum("bjpq,bjq->bjp", ya, bc)
        y2_local = torch.einsum("bjpq,bjq->bjp", Bloc[:, c], bc)
        y2_cross = _cross_y2(S1, probe[:, c], lam[:, c], phi[:, c],
                             v_rs[:, c], bc)
        y1s.append(y1c)
        y2s.append(y2_carried + y2_local + y2_cross)
        if diag:
            pc = Pc[:, c]
            PS1 = pc.unsqueeze(-2) * S1
            PXi = Xi * (pc.unsqueeze(-1) * pc.unsqueeze(-2)).unsqueeze(-3)
        else:
            Gc = Pc[:, c]
            PS1 = S1 @ Gc.transpose(-1, -2)
            PXi = Gc.unsqueeze(-3) @ Xi @ Gc.transpose(-1, -2).unsqueeze(-3)
            PXi = 0.5 * (PXi + PXi.transpose(-1, -2))
            n = S1.shape[-1]
            PXi = PXi.reshape(B, P, P, n, n)
            PXi = 0.5 * (PXi - PXi.transpose(1, 2))
            PXi = PXi.reshape(B, P * P, n, n)
        Xi = PXi + Xi2c[:, c] + _cross_xi(S1, Tm[:, c], P)
        S1 = PS1 + Z1c[:, c]
    y1 = torch.stack(y1s, dim=1).reshape(B, L, P)
    y2 = torch.stack(y2s, dim=1).reshape(B, L, P)
    return y1, y2, S1, Xi


def scan_ow_chunked(log_alpha, w, r, k, v, q, q2=None, bv=None, state0=None,
                    chunk=64, use_checkpoint=False, weight="ones",
                    phase_a="eager"):
    """use_checkpoint: P<=8 rematerializes only Phase B/C (Phase A summaries
    fit 11 GB). P>8 wraps the whole scan so the B/C graph does not OOM."""
    if q2 is None:
        q2 = q
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (log_alpha, w, r, k, v, q, q2, bv))
    P = v.shape[-1]
    if use_checkpoint and needs_grad and P > 8:
        has_state = state0 is not None
        outer = [log_alpha, w, r, k, v, q, q2, bv]
        present = [t is not None for t in outer]
        packed = [t for t in outer if t is not None]
        if has_state:
            packed += [state0[0], state0[1]]

        def _fn(*ts):
            it = iter(ts)
            a8 = [next(it) if p else None for p in present]
            st = (next(it), next(it)) if has_state else None
            y1, y2, (S1, Xi) = _scan_ow_body(*a8, state0=st, chunk=chunk,
                                             weight=weight, phase_a=phase_a,
                                             inner_ckpt=False, ckpt_bc=False)
            return y1, y2, S1, Xi

        y1, y2, S1, Xi = checkpoint(_fn, *packed, use_reentrant=False,
                                    preserve_rng_state=False)
        return y1, y2, (S1, Xi)
    return _scan_ow_body(log_alpha, w, r, k, v, q, q2, bv, state0=state0,
                         chunk=chunk, weight=weight, phase_a=phase_a,
                         inner_ckpt=False,
                         ckpt_bc=use_checkpoint and needs_grad and P <= 8)


def _scan_ow_body(log_alpha, w, r, k, v, q, q2, bv, state0=None,
                  chunk=64, weight="ones", phase_a="eager",
                  inner_ckpt=False, ckpt_bc=False):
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
            rs(q2, n))
    fused = False
    if phase_a == "fused":
        from .fused_ow import fused_ow_supported, phase_a_ow_fused
        fused = fused_ow_supported(w, r, alpha)
        if fused:
            diag = False
        else:
            global _FUSED_OW_FALLBACK_WARNED
            if not _FUSED_OW_FALLBACK_WARNED:
                import sys
                print("[scan_ow] fused phase A unsupported for this call "
                      "(needs CUDA and key_dim=16) — falling back to eager",
                      file=sys.stderr)
                _FUSED_OW_FALLBACK_WARNED = True
    if fused:
        outs = phase_a_ow_fused(*args, weight=weight)
    else:

        def _run(a, ww, rr, kk, vv, qq, qq2):
            return _phase_a_ow(a, ww, rr, kk, vv, qq, qq2, weight)

        needs_grad = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad for t in args)
        if inner_ckpt and needs_grad:
            outs = checkpoint(_run, *args, use_reentrant=False,
                              preserve_rng_state=False)
        else:
            outs = _run(*args)
    qt, qt2, z1q, probe, lam, Bloc, phi, T, Pc, Z1c, Xi2c = outs
    S1, Xi = _zeros_ow(B, P, n, alpha) if state0 is None else state0
    flags = torch.tensor([float(diag), float(bv is None)], device=alpha.device)
    bv_t = v if bv is None else bv
    bc_args = (qt, qt2, z1q, probe, lam, Bloc, phi, T, Pc, Z1c, Xi2c,
               v, S1, Xi, flags, bv_t)
    if ckpt_bc:
        y1, y2, S1, Xi = checkpoint(_phase_bc_ow, *bc_args,
                                    use_reentrant=False,
                                    preserve_rng_state=False)
    else:
        y1, y2, S1, Xi = _phase_bc_ow(*bc_args)
    return y1, y2, (S1, Xi)


def scan_ow(log_alpha, w, r, k, v, q, q2=None, bv=None, state0=None,
            impl="chunked", chunk=64, use_checkpoint=False, weight="ones"):
    if impl == "reference":
        return scan_ow_reference(log_alpha, w, r, k, v, q, q2, bv, state0,
                                 weight=weight)
    if impl == "fused":
        return scan_ow_chunked(log_alpha, w, r, k, v, q, q2, bv, state0,
                               chunk=chunk, use_checkpoint=use_checkpoint,
                               weight=weight, phase_a="fused")
    if impl == "cloud":
        # memory-rich profile (A100/H100): no checkpointing, per-token
        # kernel snapshots, optional TF32/compile — see src/cloud.py
        from .scan_cloud import scan_ow_cloud
        return scan_ow_cloud(log_alpha, w, r, k, v, q, q2, bv, state0,
                             chunk=chunk, weight=weight)
    # "matmul" has no overwrite form — eager chunked
    return scan_ow_chunked(log_alpha, w, r, k, v, q, q2, bv, state0,
                           chunk=chunk, use_checkpoint=use_checkpoint,
                           weight=weight)
