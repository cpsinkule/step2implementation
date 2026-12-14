"""Effective (transported) read geometry of the delta-rule state.

A write v_j ⊗ k_j does not sit in the state as written: each later
transition G_ℓ = (I + w_ℓ r_ℓᵀ) diag(α_ℓ)  (gdn2: w = -k, r = b⊙k) acts on
its address, so the coefficient with which the query at t reads it is

    R_eff[t, j] = q_tᵀ G_t G_{t-1} ⋯ G_{j+1} k_j
                = (G_{j+1}ᵀ ⋯ G_tᵀ q_t) · k_j,          y_t = Σ_{j≤t} R_eff[t, j] v_j.

`transport_reads` forms the full lower-triangular R_eff with a two-level
chunk scheme (sequential depth C + L/C instead of L): within each chunk
the queries are pulled back to the chunk start (Qs) and the writes pushed
forward to the chunk end (A); chunk operators P_c = G_end ⋯ G_start are
multiplied across chunks; cross-chunk entries are Qsᵀ (P ⋯ P) A and
same-chunk entries come from the within-chunk loop. `effective_reads_loop`
is the plain O(L)-depth reference.

`effective_read_loss` is the post-ignition intervention: at actual read
positions t with designated correct write j*(t), penalize the transported
harmful reads relative to the correct one,

    M_tj  = |R_eff[t, j]| · sg(a_j),     a_j = |v_j| (post write gate)
    L_eff = E_t [ 1[M_{t,j*} > τ] · mean_{j ∈ H_t} (M_tj / (sg(M_{t,j*}) + ε))² ],

H_t = other pairs' value positions whose value differs from the answer.
Same-value writes get no penalty; queries whose correct read is absent
(M* ≤ τ) are gated off so the loss never tries to organize a retrieval
that has not formed.

form="signed" matches the scan readout y = Σ_j R_j v_j: η = Σ_{j∈H} R_j sg(v_j)
against the correct contribution σ = R_* sg(v_*),

    L_signed = E_t [ 1[M* > τ] · ||η||² / (||σ||² + ε) ].

Cancellation of opposite-sign harmful reads counts as success; inflating
unrelated |R| mass cannot dilute the ratio. Uniform scale of R leaves L
unchanged. Gradients flow through harmful and correct R_eff (v is detached).
"""

import torch
import torch.nn.functional as F


def _no_dynamo(fn):
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    return disable(fn) if disable is not None else fn


def effective_reads_loop(log_alpha, w, r, k, q):
    """Reference: R_eff[b, t, j] for all j ≤ t by an L-step backward
    transport of every query covector (G_ℓᵀ u = α_ℓ ⊙ (u + r_ℓ (w_ℓ · u)))."""
    BH, L, n = k.shape
    alpha = log_alpha.exp()
    U = q.clone()
    R = q.new_zeros(BH, L, L)
    tpos = torch.arange(L, device=q.device)[None, :, None]
    for ell in range(L - 1, -1, -1):
        R[:, :, ell] = (U * k[:, ell, None, :]).sum(-1)
        Un = U
        if w is not None:
            wu = (U * w[:, ell, None, :]).sum(-1, keepdim=True)
            Un = U + wu * r[:, ell, None, :]
        Un = Un * alpha[:, ell, None, :]
        U = torch.where(tpos >= ell, Un, U)      # only t >= ell see G_ell
    return R.tril()


def transport_reads(log_alpha, w, r, k, q, chunk=32):
    """Chunked R_eff [BH, L, L] (lower-triangular), differentiable.

    log_alpha/k/q: [BH, L, n]; w, r: [BH, L, n] or both None (diagonal G).
    """
    BH, L, n = k.shape
    C = max(2, min(chunk, L))
    NC = -(-L // C)
    pad = NC * C - L
    alpha = log_alpha.exp()
    if pad:
        alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)      # identity steps
        k = F.pad(k, (0, 0, 0, pad))
        q = F.pad(q, (0, 0, 0, pad))
        if w is not None:
            w = F.pad(w, (0, 0, 0, pad))
            r = F.pad(r, (0, 0, 0, pad))
    a = alpha.view(BH, NC, C, n)
    kc, qc = k.view(BH, NC, C, n), q.view(BH, NC, C, n)
    wc = None if w is None else w.view(BH, NC, C, n)
    rc = None if r is None else r.view(BH, NC, C, n)
    dev = k.device

    # within-chunk backward transport of the queries: R_in[t, j] for j <= t
    # in the same chunk, and Qs = G_startᵀ ⋯ G_tᵀ q_t
    U = qc
    cols = []
    tpos = torch.arange(C, device=dev)[None, None, :, None]
    for ell in range(C - 1, -1, -1):
        cols.append((U * kc[:, :, ell, None, :]).sum(-1))       # [BH, NC, C(t)]
        Un = U
        if wc is not None:
            wu = (U * wc[:, :, ell, None, :]).sum(-1, keepdim=True)
            Un = U + wu * rc[:, :, ell, None, :]
        Un = Un * a[:, :, ell, None, :]
        U = torch.where(tpos >= ell, Un, U)
    Qs = U
    R_in = torch.stack(cols[::-1], dim=-1).tril()              # [BH, NC, C, C]

    # forward: writes pushed to the chunk end, A_j = G_end ⋯ G_{j+1} k_j,
    # and the chunk operator P_c = G_end ⋯ G_start (columns = key vectors)
    A = torch.zeros_like(kc)
    jpos = torch.arange(C, device=dev)[None, None, :, None]
    Pc = torch.eye(n, device=dev, dtype=k.dtype).expand(BH, NC, n, n)
    for ell in range(C):
        An = A * a[:, :, ell, None, :]
        DX = a[:, :, ell, :, None] * Pc
        if wc is not None:
            An = An + (An * rc[:, :, ell, None, :]).sum(-1, keepdim=True) \
                * wc[:, :, ell, None, :]
            DX = DX + wc[:, :, ell, :, None] * (
                rc[:, :, ell, :, None] * DX).sum(-2, keepdim=True)
        A = torch.where(jpos < ell, An, A)
        A = torch.where(jpos == ell, kc[:, :, ell, None, :], A)
        Pc = DX

    # cross-chunk operators T[ct, cj] = P_{ct-1} ⋯ P_{cj+1}  (cj < ct)
    eye = torch.eye(n, device=dev, dtype=k.dtype)
    cj = torch.arange(NC, device=dev)[None, :, None, None]
    rows, prev = [], None
    for ct in range(NC):
        if ct == 0:
            row = torch.zeros(BH, NC, n, n, device=dev, dtype=k.dtype)
        else:
            row = torch.matmul(Pc[:, ct - 1, None], prev)
            row = torch.where(cj == ct - 1, eye, row)
            row = torch.where(cj >= ct, torch.zeros_like(row), row)
        rows.append(row)
        prev = row
    T = torch.stack(rows, dim=1)                                # [BH, NC(ct), NC(cj), n, n]

    QM = torch.einsum("bctn,bcdnm->bcdtm", Qs, T)
    R_x = torch.einsum("bcdtm,bdjm->bcdtj", QM, A)             # [BH, NC, NC, C, C]
    diag = torch.eye(NC, device=dev, dtype=k.dtype)[None, :, :, None, None]
    R_all = R_x + diag * R_in[:, :, None]
    R = R_all.permute(0, 1, 3, 2, 4).reshape(BH, NC * C, NC * C)
    return R[:, :L, :L]


def effective_read_loss(R, v, targets, tau=0.1, eps=1e-6, form="relative"):
    """R: [B, H, L, L] transported reads; v: [B, H, L, P] post write gate;
    targets: dict from `mqar_read_targets` (qpos/jstar [B, nq], harm/safe
    [B, nq, L] bool). Returns (loss, stats).

    form="relative": mean_{j in H_t} (M_tj / (sg(M_tj*) + eps))^2. The
        stop-gradient reference leaves uniform shrinkage of every transported
        read as a descent direction (the RMS-normalized readout makes that
        free for the task), and once M* drops below tau the gate switches the
        term off — a scale escape (observed 2026-08-28: corr mass 0.27 -> 0.014
        in 500 steps at w=1 with accuracy intact).
    form="fraction": sum_{j in H_t} M_tj^2 / (sum_{j<=t} M_tj^2 + eps), the
        harmful share of the total transported read energy at the query, no
        stop-gradient in the denominator: invariant to uniform scale, so it
        can only fall by rotating harmful reads away or growing the others.
    form="signed": ||Σ_{j in H} R_j sg(v_j)||² / (||R_* sg(v_*)||² + eps),
        the residual interference of the linear readout. Opposite-sign
        harms cancel; junk |R| outside H does not dilute the denom.
    form="sfrac": ||η||² / (||η||² + ||σ||² + eps) — the same quantity
        bounded to [0, 1) so a 10x interference regime cannot swamp the task
        loss."""
    if form not in ("relative", "fraction", "signed", "sfrac"):
        raise ValueError(f"unknown effective form {form!r}")
    B, H, L, _ = R.shape
    qpos, jstar = targets["qpos"], targets["jstar"]
    harm, safe = targets["harm"], targets["safe"]
    nq = qpos.shape[1]
    zero = R.new_zeros(())
    if nq == 0:
        return zero, {}
    a = v.detach().norm(dim=-1)                                 # [B, H, L]
    Rq = R.gather(2, qpos[:, None, :, None].expand(B, H, nq, L))  # rows at queries
    M = Rq.abs() * a[:, :, None, :]
    jidx = jstar[:, None, :, None].expand(B, H, nq, 1)
    Rstar = Rq.gather(3, jidx).squeeze(-1)                      # [B, H, nq]
    Mstar = M.gather(3, jidx).squeeze(-1).detach()
    gate = (Mstar > tau).to(R.dtype)
    hm = harm[:, None].to(R.dtype)                              # [B, 1, nq, L]
    sm = safe[:, None].to(R.dtype)
    n_h = hm.sum(-1).clamp_min(1.0)
    if form in ("signed", "sfrac"):
        vd = v.detach()
        eta = torch.matmul(Rq * hm, vd)                         # [B, H, nq, P]
        vstar = vd.gather(2, jstar[:, None, :, None].expand(B, H, nq, vd.shape[-1]))
        sig = Rstar[..., None] * vstar
        e2, s2 = eta.square().sum(-1), sig.square().sum(-1)
        if form == "sfrac":
            # bounded signed form: net-harmful share of the readout energy,
            # in [0, 1). Same zeros/fixed points as "signed"; the raw ratio
            # reached ~10^3 at 256 pairs (interference 18x) and wrecked the
            # model at w=1 within 500 steps.
            per_q = e2 / (e2 + s2 + eps)
        else:
            per_q = e2 / (s2 + eps)
    elif form == "fraction":
        M2 = M.square()
        per_q = (M2 * hm).sum(-1) / (M2.sum(-1) + eps)
    else:
        rel = (M / (Mstar[..., None] + eps)).square()
        per_q = (rel * hm).sum(-1) / n_h
    n_gated = gate.sum().clamp_min(1.0)
    loss = (per_q * gate).sum() / n_gated

    with torch.no_grad():
        Rd, Md = Rq.detach(), M.detach()
        n_hp, n_sp = hm.sum().clamp_min(1.0), sm.sum().clamp_min(1.0)
        harm_abs = (Rd.abs() * hm).sum() / (n_hp * H)
        corr_abs = Rstar.detach().abs().mean()
        harm_mass = (Md * hm).sum() / (n_hp * H)
        safe_mass = (Md * sm).sum() / (n_sp * H)
        corr_mass = Mstar.mean()
        # interference vector eta_t = sum_{j in H_t} R[t, j] v_j vs the
        # correct contribution R[t, j*] v_{j*}
        eta = torch.matmul(Rd * hm, v.detach())                 # [B, H, nq, P]
        vstar = v.detach().gather(
            2, jstar[:, None, :, None].expand(B, H, nq, v.shape[-1]))
        sig = Rstar.detach()[..., None] * vstar
        interf = ((eta.norm(dim=-1) * gate).sum()
                  / (sig.norm(dim=-1) * gate).sum().clamp_min(eps))
        stats = {
            "alloc_loss": loss.detach(),
            "alloc_rho_eff": harm_abs / (corr_abs + eps),
            "alloc_corr_abs": corr_abs,
            "alloc_harm_abs": harm_abs,
            "alloc_mass_ratio": harm_mass / (corr_mass + eps),
            "alloc_corr_mass": corr_mass,
            "alloc_safe_mass": safe_mass,
            "alloc_interf": interf,
            "alloc_gate_frac": gate.mean(),
        }
    return loss, stats


def _eff_aux_impl(head_args, targets, B, H, chunk, tau, form="relative"):
    log_alpha, w, r, k, v, q = head_args
    L = k.shape[1]
    R = transport_reads(log_alpha, w, r, k, q, chunk=chunk)
    return effective_read_loss(R.view(B, H, L, L),
                               v.view(B, H, L, v.shape[-1]), targets, tau=tau,
                               form=form)


# Eager, the unrolled transport is ~7k small kernel launches per step and
# CPU-bound; traced by torch.compile (static shapes: the loops unroll and
# fuse) it is a few dozen kernels. STEP2_EFF_EAGER=1 keeps it out of the
# graph if the compiler misbehaves.
_eff_aux_eager = _no_dynamo(_eff_aux_impl)


def effective_read_aux(head_args, targets, B, H, chunk, tau, form="relative"):
    """Block-side entry point."""
    import os
    if os.environ.get("STEP2_EFF_EAGER") == "1":
        return _eff_aux_eager(head_args, targets, B, H, chunk, tau, form)
    return _eff_aux_impl(head_args, targets, B, H, chunk, tau, form)
