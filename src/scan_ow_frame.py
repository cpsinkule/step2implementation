"""Overwrite-residue scan with a transient repair-frame readout.

Same grade-1 state S ∈ K⊗V and same overwrite residue
Ξ ∈ Sym²K⊗Λ²V as scan_ow. The increment is unchanged:

    S^{dec} = S_{t-1} D_t
    u_t     = S^{dec} k_t
    Ξ_t     = Sym²G_t(Ξ_{t-1}) + λ_t (u_t ∧ v_t) ⊗ k_t^{⊗2}
    S_t     = G_t S_{t-1} + v_t ⊗ k_t
    y¹_t    = S_t q_t

The read is the generalization q^{⊙2} → q⊙r of the tied overwrite
readout. Mixed-contract one K-index with the ordinary grade-1 query q
and one V-index with b, producing a transient / query-conditioned
repair frame (not written back into S):

    C_t = ι_{q_t ⊗ b_t} Ξ_t ∈ K⊗V
    y²_t = C_t r_query_t

Equivalently y² = ι_r ι_{q⊗b} Ξ. For one overwrite atom this is
q(k) r_query(k) (u∧v)b. When r_query = q the read reduces to the
existing (qᵀ Ξ q) b. Because Ξ is K-symmetric, qᵀΞr = rᵀΞq; the
unsymmetrized outer product q⊗r is enough.

The remaining-K query is r_query (None ⇒ tied to q). The scan argument
`r` is still the GDN rank-one factor of G = (I + w rᵀ) diag(α).

Chunked readout: φ²_{j,s} becomes φ^L_{j,s} φ^R_{j,s} with
φ^L = q_jᵀ P_{j←s} k_s and φ^R = r_query_jᵀ P_{j←s} k_s. Carried Ξ
uses Q_j = q̃_j ⊗ r̃_j. Local B_j = q_jᵀ Ξ_j^{local} r_query_j.

Fused Phase A is src/fused_ow_frame.py (impl="fused"). matmul remaps to
chunked. Persistent S ← S + η C is out of scope (state-dependent, breaks
the affine chunk law under b = y¹).
"""
import torch
from torch.utils.checkpoint import checkpoint

from .algebra import apply_G, apply_sym2, mixed_contract_xi, overwrite_inc, overwrite_lambda
from .scan_ow import _cross_xi, _probe_u, _zeros_ow


def _contract_qr(Xi, q, r_query, P):
    """B = qᵀ Ξ r_query ∈ Λ²V, flattened Ξ [..., P·P, n, n] -> [..., P, P]."""
    X = Xi.reshape(*Xi.shape[:-3], P, P, Xi.shape[-2], Xi.shape[-1])
    return torch.einsum("...pqij,...i,...j->...pq", X, q, r_query)


def scan_ow_frame_reference(log_alpha, w, r, k, v, q, r_query=None, bv=None,
                            state0=None, weight="ones"):
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    if r_query is None:
        r_query = q
    alpha = torch.exp(log_alpha)
    S1, Xi = _zeros_ow(B, P, n, alpha) if state0 is None else state0
    y1s, y2s = [], []
    for t in range(L):
        at = alpha[:, t]
        wt = None if w is None else w[:, t]
        rt = None if r is None else r[:, t]
        kt, vt, qt, rqt = k[:, t], v[:, t], q[:, t], r_query[:, t]
        lam = overwrite_lambda(wt, rt, kt, weight)
        u = _probe_u(S1, at, kt)
        Xi = apply_sym2(at, wt, rt, Xi) + lam.reshape(B, 1, 1, 1) * overwrite_inc(u, vt, kt)
        S1 = apply_G(at, wt, rt, S1) + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        y1 = (S1 * qt.unsqueeze(-2)).sum(-1)
        b = y1 if bv is None else bv[:, t]
        C = mixed_contract_xi(Xi, qt, b, P)
        y1s.append(y1)
        y2s.append((C * rqt.unsqueeze(-2)).sum(-1))
    return torch.stack(y1s, 1), torch.stack(y2s, 1), (S1, Xi)


def _phase_a_ow_frame(alpha, w, r, k, v, q, r_query, weight_flag):
    """Chunk-local summaries + pullbacks. Leading dims [B, NC, C, ·].

    probe[s] uses the exclusive prefix (before G_s). φ^L[j,s] / φ^R[j,s]
    transport k_s by G_j…G_{s+1} (after the increment at s) against q_j
    and r_query_j. B_local[j] = q_jᵀ Ξ2_j r_query_j.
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
    qts, rts, z1qs, probes, lams, Blocs = [], [], [], [], [], []
    keys_now = None
    phi_L_rows, phi_R_rows = [], []
    for j in range(C):
        aj = alpha[:, :, j]
        wj = None if diag else w[:, :, j]
        rj = None if diag else r[:, :, j]
        kj, vj, qj, rqj = k[:, :, j], v[:, :, j], q[:, :, j], r_query[:, :, j]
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
        phi_L_rows.append((keys_now * qj.unsqueeze(2)).sum(-1))
        phi_R_rows.append((keys_now * rqj.unsqueeze(2)).sum(-1))
        lam = overwrite_lambda(wj, rj, kj, weight_flag)
        lams.append(lam)
        u = _probe_u(Z1, aj, kj)
        Xi2 = apply_sym2(aj, wj, rj, Xi2) + lam.reshape(B, NC, 1, 1, 1) * overwrite_inc(u, vj, kj)
        Z1 = apply_G(aj, wj, rj, Z1) + vj.unsqueeze(-1) * kj.unsqueeze(-2)
        if diag:
            qts.append(Pex * qj)
            rts.append(Pex * rqj)
        else:
            qts.append((Pex * qj.unsqueeze(-1)).sum(-2))
            rts.append((Pex * rqj.unsqueeze(-1)).sum(-2))
        z1qs.append((Z1 * qj.unsqueeze(-2)).sum(-1))
        Blocs.append(_contract_qr(Xi2, qj, rqj, P))
    pad = []
    pad_R = []
    for j, (row_L, row_R) in enumerate(zip(phi_L_rows, phi_R_rows)):
        extra = C - (j + 1)
        if extra:
            pad.append(torch.nn.functional.pad(row_L, (0, extra)))
            pad_R.append(torch.nn.functional.pad(row_R, (0, extra)))
        else:
            pad.append(row_L)
            pad_R.append(row_R)

    def stack2(xs):
        return torch.stack(xs, dim=2)

    from .fused_ow import _ow_T
    kend, probe, lam = keys_now, stack2(probes), stack2(lams)
    T = _ow_T(lam, v, kend, probe)
    return (stack2(qts), stack2(rts), stack2(z1qs), probe, lam,
            stack2(Blocs), torch.stack(pad, dim=2), torch.stack(pad_R, dim=2),
            T, Pex, Z1, Xi2)


def _cross_y2_frame(S0, probe, lam, phi_L, phi_R, v, b):
    """y2_cross[j,p] from carried S0. phi_* are lower-triangular (s≤j)."""
    C = phi_L.shape[-1]
    u = torch.einsum("bpn,bcn->bcp", S0, probe)
    coef = lam.unsqueeze(-2) * phi_L * phi_R
    tril = torch.tril(torch.ones(C, C, dtype=phi_L.dtype, device=phi_L.device))
    coef = coef * tril
    bvdot = torch.einsum("bjp,bsp->bjs", b, v)
    budot = torch.einsum("bjp,bsp->bjs", b, u)
    return (torch.einsum("bjs,bsp->bjp", coef * bvdot, u)
            - torch.einsum("bjs,bsp->bjp", coef * budot, v))


_FUSED_OW_FRAME_FALLBACK_WARNED = False


def _phase_bc_ow_frame(qt, rt, z1q, probe, lam, Bloc, phi_L, phi_R, Tm, Pc,
                       Z1c, Xi2c, v, S1, Xi, flags, bv):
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
        Qj = qt[:, c].unsqueeze(-1) * rt[:, c].unsqueeze(-2)
        ya = torch.einsum("bxnm,bjnm->bjx", Xi, Qj).reshape(B, C, P, P)
        y2_carried = torch.einsum("bjpq,bjq->bjp", ya, bc)
        y2_local = torch.einsum("bjpq,bjq->bjp", Bloc[:, c], bc)
        y2_cross = _cross_y2_frame(S1, probe[:, c], lam[:, c],
                                   phi_L[:, c], phi_R[:, c],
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


def scan_ow_frame_chunked(log_alpha, w, r, k, v, q, r_query=None, bv=None,
                          state0=None, chunk=64, use_checkpoint=False,
                          weight="ones", phase_a="eager"):
    """use_checkpoint: P<=8 rematerializes only Phase B/C. P>8 wraps the
    whole scan so the B/C graph does not OOM an 11 GB card."""
    if r_query is None:
        r_query = q
    import torch as _t
    needs_grad = _t.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (log_alpha, w, r, k, v, q, r_query, bv))
    P = v.shape[-1]
    if use_checkpoint and needs_grad and P > 8:
        has_state = state0 is not None
        outer = [log_alpha, w, r, k, v, q, r_query, bv]
        present = [t is not None for t in outer]
        packed = [t for t in outer if t is not None]
        if has_state:
            packed += [state0[0], state0[1]]

        def _fn(*ts):
            it = iter(ts)
            a8 = [next(it) if pr else None for pr in present]
            st = (next(it), next(it)) if has_state else None
            y1, y2, (S1, Xi) = _scan_ow_frame_body(
                *a8, state0=st, chunk=chunk, weight=weight, phase_a=phase_a,
                ckpt_bc=False)
            return y1, y2, S1, Xi

        y1, y2, S1, Xi = checkpoint(_fn, *packed, use_reentrant=False,
                                    preserve_rng_state=False)
        return y1, y2, (S1, Xi)
    return _scan_ow_frame_body(log_alpha, w, r, k, v, q, r_query, bv,
                               state0=state0, chunk=chunk, weight=weight,
                               phase_a=phase_a,
                               ckpt_bc=use_checkpoint and needs_grad
                               and P <= 8)


def _scan_ow_frame_body(log_alpha, w, r, k, v, q, r_query, bv,
                        state0=None, chunk=64, weight="ones",
                        phase_a="eager", ckpt_bc=False):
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
            rs(r_query, n))
    fused = False
    if phase_a == "fused":
        from .fused_ow import fused_ow_supported
        from .fused_ow_frame import phase_a_ow_frame_fused
        fused = fused_ow_supported(w, r, alpha)
        if fused:
            diag = False
        else:
            global _FUSED_OW_FRAME_FALLBACK_WARNED
            if not _FUSED_OW_FRAME_FALLBACK_WARNED:
                import sys
                print("[scan_ow_frame] fused phase A unsupported for this "
                      "call (needs CUDA and key_dim=16) — falling back to "
                      "eager", file=sys.stderr)
                _FUSED_OW_FRAME_FALLBACK_WARNED = True
    if fused:
        outs = phase_a_ow_frame_fused(*args, weight=weight)
    else:

        def _run(a, ww, rr, kk, vv, qq, rq):
            return _phase_a_ow_frame(a, ww, rr, kk, vv, qq, rq, weight)

        # phase-A-only checkpointing is superseded by the full-scan
        # wrapper in scan_ow_frame_chunked
        outs = _run(*args)
    qt, rt, z1q, probe, lam, Bloc, phi_L, phi_R, T, Pc, Z1c, Xi2c = outs
    S1, Xi = _zeros_ow(B, P, n, alpha) if state0 is None else state0
    flags = torch.tensor([float(diag), float(bv is None)], device=alpha.device)
    bv_t = v if bv is None else bv
    bc_args = (qt, rt, z1q, probe, lam, Bloc, phi_L, phi_R, T, Pc, Z1c, Xi2c,
               v, S1, Xi, flags, bv_t)
    if ckpt_bc:
        y1, y2, S1, Xi = checkpoint(_phase_bc_ow_frame, *bc_args,
                                    use_reentrant=False,
                                    preserve_rng_state=False)
    else:
        y1, y2, S1, Xi = _phase_bc_ow_frame(*bc_args)
    return y1, y2, (S1, Xi)


def scan_ow_frame(log_alpha, w, r, k, v, q, r_query=None, bv=None, state0=None,
                  impl="chunked", chunk=64, use_checkpoint=False, weight="ones"):
    if impl == "reference":
        return scan_ow_frame_reference(log_alpha, w, r, k, v, q, r_query, bv,
                                       state0, weight=weight)
    if impl == "fused":
        return scan_ow_frame_chunked(log_alpha, w, r, k, v, q, r_query, bv,
                                     state0, chunk=chunk,
                                     use_checkpoint=use_checkpoint,
                                     weight=weight, phase_a="fused")
    if impl == "cloud":
        # memory-rich profile (A100/H100): no checkpointing, per-token
        # kernel snapshots, optional TF32/compile — see src/cloud.py
        from .scan_cloud import scan_ow_frame_cloud
        return scan_ow_frame_cloud(log_alpha, w, r, k, v, q, r_query, bv,
                                   state0, chunk=chunk, weight=weight)
    # "matmul" has no overwrite-frame form — eager chunked
    return scan_ow_frame_chunked(log_alpha, w, r, k, v, q, r_query, bv, state0,
                                 chunk=chunk, use_checkpoint=use_checkpoint,
                                 weight=weight)
