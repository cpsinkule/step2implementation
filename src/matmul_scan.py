"""Matmul-form (SSD/GLA-style) step-2 scan — tensor-core-eligible path.

Reformulates the within-chunk recurrence as dense masked contractions so that
cuBLAS executes it — and, on Ampere+ with TF32/bf16 matmul precision enabled,
tensor cores. Autograd differentiates the einsums, so no custom backward.

Derivation (per head; diagonal G = diag(alpha), cumulative in-chunk log-decay
ℓ_j = Σ_{i≤j} log α_i; all exponents below are ℓ_j − ℓ_s ≤ 0 for s ≤ j, so
mask future positions before exponentiating):

  degree 1:  y1_j[p] = Σ_{s≤j} Σ_x q_{j,x} e^{ℓ_j−ℓ_s}_x k_{s,x} v_{s,p}
  degree 2:  Ω_j accumulates ½ v_s v_{s'} (e^{ℓ_j−ℓ_s}k_s) ∧ (e^{ℓ_j−ℓ_{s'}}k_{s'})
             over s < s' ≤ j, so with the Gram-like matrices
                 A[j,s] = Σ_x qa_{j,x} e^{ℓ_j−ℓ_s}_x k_{s,x}   (s ≤ j)
                 Bm[j,s] = same with qb,
             y2_j[p] = ½ Σ_{s'≤j} v_{s',p} (Bm[j,s']·CA[j,s',p]
                                            − A[j,s']·CB[j,s',p])
             where CA[j,s',p] = Σ_{s<s'} A[j,s] v_{s,p} (exclusive cumsum).

Carried chunk-start state (S1_c, Ω_c) enters through e^{ℓ_j} pullbacks plus a
carried∧write cross term; chunk-end states are computed the same way so chunks
chain sequentially (NC ≤ 16 python iterations of large batched ops).

Covers the whole transition family: scan_matmul_diag for diagonal
(w = r = None), scan_matmul_wy for rank-one/delta-rule via the WY/UT
transform (one batched unit-triangular [CxC] solve per chunk turns every
propagator contraction into a masked matmul; the degree-2 assembly is then
shared with the diagonal path).
"""
import torch

from .algebra import wedge


def _causal_decay(ell, mask):
    """Decay from each write s to each query j, zero for s > j."""
    diff = ell[:, :, None, :] - ell[:, None, :, :]
    # Future entries can have large positive differences. Masking after
    # exp would produce inf * 0 and contaminate both outputs and gradients.
    return diff.masked_fill(~mask[..., None], -torch.inf).exp()


def _chunk_terms(la, k, v, q, qa, qb):
    """All within-chunk quantities for one chunk. Shapes [B, C, ·]."""
    B, C, n = la.shape
    ell = la.cumsum(dim=1)                                   # [B, C, n]
    idx = torch.arange(C, device=la.device)
    D = _causal_decay(ell, idx[:, None] >= idx[None, :])
    dec = torch.exp(ell)                                     # e^{ℓ_j}, ≤ 1

    y1_in = torch.einsum("bjsx,bjx,bsx,bsp->bjp", D, q, k, v)
    outs = dict(dec=dec, ell=ell, y1_in=y1_in)
    if qa is not None:
        A = torch.einsum("bjsx,bjx,bsx->bjs", D, qa, k)
        Bm = torch.einsum("bjsx,bjx,bsx->bjs", D, qb, k)
        outs.update(A=A, Bm=Bm, y2_in=_pair_y2(A, Bm, v))
    return outs


def scan_matmul_diag(log_alpha, k, v, q, qa=None, qb=None, state0=None,
                     chunk=64):
    """Diagonal-family step-2 scan in matmul form. Same contract as scan()."""
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    degree2 = qa is not None
    if L % chunk != 0:
        raise ValueError(f"L={L} not divisible by chunk={chunk}")
    NC, C = L // chunk, chunk

    def rs(t, d):
        return t.reshape(B, NC, C, d)

    la, kc, vc, qc = rs(log_alpha, n), rs(k, n), rs(v, P), rs(q, n)
    qac = rs(qa, n) if degree2 else None
    qbc = rs(qb, n) if degree2 else None

    if state0 is None:
        S1 = torch.zeros(B, P, n, dtype=v.dtype, device=v.device)
        Om = (torch.zeros(B, P, n, n, dtype=v.dtype, device=v.device)
              if degree2 else None)
    else:
        S1, Om = state0
    y1s, y2s = [], []
    for c in range(NC):
        t = _chunk_terms(la[:, c], kc[:, c], vc[:, c], qc[:, c],
                         qac[:, c] if degree2 else None,
                         qbc[:, c] if degree2 else None)
        dec, vch, kch = t["dec"], vc[:, c], kc[:, c]
        # carried degree-1 pullback + in-chunk part
        y1 = t["y1_in"] + torch.einsum(
            "bjx,bpx->bjp", qc[:, c] * dec, S1)
        y1s.append(y1)
        # ks̃[s] = e^{ℓ_end − ℓ_s} k_s ;  end-decay for carried state
        dec_end = dec[:, -1]                                  # e^{ℓ_C}
        kst = torch.exp(t["ell"][:, -1:, :] - t["ell"]) * kch  # [B, C, n]
        W = torch.einsum("bsp,bsx->bpx", vch, kst)
        S1_new = S1 * dec_end[:, None, :] + W
        if degree2:
            qa_d = qac[:, c] * dec
            qb_d = qbc[:, c] * dec
            # carried Ω pullback + carried∧write cross + in-chunk pairs
            y2 = t["y2_in"]
            y2 = y2 + torch.einsum("bjx,bpxy,bjy->bjp", qa_d, Om, qb_d)
            SA = torch.einsum("bjx,bpx->bjp", qa_d, S1)
            SB = torch.einsum("bjx,bpx->bjp", qb_d, S1)
            BV = torch.einsum("bjs,bsp->bjp", t["Bm"], vch)
            AV = torch.einsum("bjs,bsp->bjp", t["A"], vch)
            y2 = y2 + 0.5 * (SA * BV - SB * AV)
            y2s.append(y2)
            # chunk-end Ω: decayed carry + carried∧writes + within-chunk pairs
            Sd = S1 * dec_end[:, None, :]
            Om_new = (Om * (dec_end[:, :, None] * dec_end[:, None, :])[:, None]
                      + 0.5 * wedge(Sd, W))
            VK = vch[:, :, :, None] * kst[:, :, None, :]      # [B, s, P, n]
            CV = VK.cumsum(dim=1) - VK                        # exclusive
            Om_new = Om_new + 0.5 * (
                torch.einsum("bspx,bspy->bpxy", CV, VK)
                - torch.einsum("bspx,bspy->bpxy", VK, CV))
            Om = Om_new
        S1 = S1_new
    y1 = torch.cat(y1s, dim=1)
    y2 = torch.cat(y2s, dim=1) if degree2 else None
    return y1, y2, (S1, Om)


def _grams(D_incl, D_str, u_list, k, w, r):
    """WY building blocks: inclusive grams M^{u,k}, M^{u,w} for each query
    stream u, plus the strict S = rᵀΔw and K = rᵀΔk matrices."""
    Ms = [(torch.einsum("bjsx,bjx,bsx->bjs", D_incl, u, k),
           torch.einsum("bjsx,bjx,bsx->bjs", D_incl, u, w)) for u in u_list]
    S = torch.einsum("bjsx,bjx,bsx->bjs", D_str, r, w)
    K = torch.einsum("bjsx,bjx,bsx->bjs", D_str, r, k)
    return Ms, S, K


def _pair_y2(A, Bm, v):
    """½ Σ_{s<s'≤j} v_s v_s' (A[j,s]Bm[j,s'] − A[j,s']Bm[j,s]) — shared with
    the diagonal path; requires A, Bm already masked to s ≤ j."""
    TA = A[:, :, :, None] * v[:, None, :, :]
    TB = Bm[:, :, :, None] * v[:, None, :, :]
    CA = TA.cumsum(dim=2) - TA
    CB = TB.cumsum(dim=2) - TB
    return 0.5 * ((TB * CA).sum(dim=2) - (TA * CB).sum(dim=2))


def scan_matmul_wy(log_alpha, w, r, k, v, q, qa=None, qb=None, state0=None,
                   chunk=64):
    """Rank-one (delta-rule) family in matmul form via the WY/UT transform.

    Within a chunk, the propagator P_{j←s} = G_j…G_{s+1} with
    G_i = (I + w_i r_iᵀ)diag(α_i) acts through the scalar chain
    c = (I − S_strict)⁻¹ K_strict (one batched unit-triangular solve), after
    which each contraction — attention-like matrices
    U[j,s] = u_jᵀP_{j←s}k_s, carried-state pullback vectors P_{j←0}ᵀu_j,
    end-transported writes P_{C←s}k_s, and the dense P_{C←0} — is a masked
    matmul. The Λ² (degree-2) assembly is then identical to the diagonal path
    with these WY-corrected quantities substituted.
    """
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    degree2 = qa is not None
    if L % chunk != 0:
        raise ValueError(f"L={L} not divisible by chunk={chunk}")
    NC, C = L // chunk, chunk

    def rs(t, d):
        return None if t is None else t.reshape(B, NC, C, d)

    la, wc, rc = rs(log_alpha, n), rs(w, n), rs(r, n)
    kc, vc, qc, qac, qbc = rs(k, n), rs(v, P), rs(q, n), rs(qa, n), rs(qb, n)

    if state0 is None:
        S1 = torch.zeros(B, P, n, dtype=v.dtype, device=v.device)
        Om = (torch.zeros(B, P, n, n, dtype=v.dtype, device=v.device)
              if degree2 else None)
    else:
        S1, Om = state0
    idx = torch.arange(C, device=v.device)
    incl = (idx[:, None] >= idx[None, :])
    strict = (idx[:, None] > idx[None, :])
    eye_c = torch.eye(C, dtype=v.dtype, device=v.device)

    y1s, y2s = [], []
    for c in range(NC):
        lam, wj, rj = la[:, c], wc[:, c], rc[:, c]
        kj, vj, qj = kc[:, c], vc[:, c], qc[:, c]
        ell = lam.cumsum(dim=1)
        D_incl = _causal_decay(ell, incl)
        D_str = D_incl * strict[..., None]
        streams = [qj] + ([qac[:, c], qbc[:, c]] if degree2 else [])
        Ms, Sm, Km = _grams(D_incl, D_str, streams, kj, wj, rj)
        A_sys = eye_c - Sm
        el = ell.exp()
        # The write and carry terms share the same triangular system.
        rhs = torch.cat((Km, rj * el), dim=-1)
        Cm, TR = torch.linalg.solve_triangular(
            A_sys, rhs, upper=False, unitriangular=True).split((C, n), dim=-1)
        # attention-like matrices and carried pullback vectors per stream
        Us, PUs = [], []
        for u_stream, (Muk, Muw) in zip(streams, Ms):
            Us.append(Muk + Muw @ Cm)
            PUs.append(u_stream * el + Muw @ TR)
        Uq, PQ = Us[0], PUs[0]
        y1 = (torch.einsum("bjs,bsp->bjp", Uq, vj)
              + torch.einsum("bjx,bpx->bjp", PQ, S1))
        y1s.append(y1)

        # end transports for chunk chaining
        dec_end = el[:, -1]
        wt = wj * D_incl[:, -1]
        kt = kj * D_incl[:, -1]
        khat = kt + torch.einsum("bis,bix->bsx", Cm, wt)
        c0 = TR @ S1.transpose(-1, -2)
        k0hat = S1 * dec_end[:, None, :] + torch.einsum("bip,bix->bpx", c0, wt)
        W = torch.einsum("bsp,bsx->bpx", vj, khat)
        S1_new = k0hat + W

        if degree2:
            Ua, Ub, PA, PB = Us[1], Us[2], PUs[1], PUs[2]
            y2 = _pair_y2(Ua, Ub, vj)
            y2 = y2 + torch.einsum("bjx,bpxy,bjy->bjp", PA, Om, PB)
            SA = torch.einsum("bjx,bpx->bjp", PA, S1)
            SB = torch.einsum("bjx,bpx->bjp", PB, S1)
            BV = torch.einsum("bjs,bsp->bjp", Ub, vj)
            AV = torch.einsum("bjs,bsp->bjp", Ua, vj)
            y2 = y2 + 0.5 * (SA * BV - SB * AV)
            y2s.append(y2)
            # chunk-end Ω
            Pfull = (torch.diag_embed(dec_end)
                     + torch.einsum("bix,biy->bxy", wt, TR))
            Oc = torch.einsum("bxu,bpuv,byv->bpxy", Pfull, Om, Pfull)
            Oc = 0.5 * (Oc - Oc.transpose(-1, -2))
            Om_new = Oc + 0.5 * wedge(k0hat, W)
            VK = vj[:, :, :, None] * khat[:, :, None, :]
            CV = VK.cumsum(dim=1) - VK
            Om_new = Om_new + 0.5 * (
                torch.einsum("bspx,bspy->bpxy", CV, VK)
                - torch.einsum("bspx,bspy->bpxy", VK, CV))
            Om = Om_new
        S1 = S1_new
    y1 = torch.cat(y1s, dim=1)
    y2 = torch.cat(y2s, dim=1) if degree2 else None
    return y1, y2, (S1, Om)
