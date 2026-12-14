"""Exterior-square (step-2) algebra over the key space K = R^n.

Per head, the block's state is (S1, Om) in (K ⊗ V) ⊕ (Λ²K ⊗ V): S1 stores one
key vector per value channel (rows, [..., P, n]) and Om one antisymmetric n×n
matrix per value channel ([..., P, n, n]), with a ∧ b := a bᵀ − b aᵀ.

Transitions use the factorization

    G x = (I + w rᵀ)(alpha ⊙ x),

and the induced action on the full exterior square is exact for any G because
Λ²G(a∧b) = (Ga)∧(Gb) holds by definition. For the factored form it reduces to

    Λ²G(Om) = M + (M r) ∧ w,     M = (alpha alphaᵀ) ⊙ Om,

where the would-be w (rᵀ M r) wᵀ term vanishes exactly since rᵀ M r = 0 for
antisymmetric M. Both the mask product and the explicit wedge are bitwise
antisymmetric in floating point, so the factored path never drifts off the
antisymmetric subspace; only dense G Om Gᵀ products (chunk stitches) do.
"""
import torch


def wedge(a, b):
    """a ∧ b = a bᵀ − b aᵀ for row vectors a, b [..., n] (broadcastable)."""
    return a.unsqueeze(-1) * b.unsqueeze(-2) - b.unsqueeze(-1) * a.unsqueeze(-2)


def apply_G(alpha, w, r, X):
    """G applied to each row of X [..., P, n]; alpha/w/r [..., n], w/r optional."""
    DX = alpha.unsqueeze(-2) * X
    if w is None:
        return DX
    rs = (DX * r.unsqueeze(-2)).sum(-1, keepdim=True)      # rᵀ(D x) per row
    return DX + rs * w.unsqueeze(-2)


def bilinear(qa, Om, qb):
    """qaᵀ Om qb per value channel: qa/qb [..., n], Om [..., P, n, n] -> [..., P]."""
    Oqb = (Om * qb.unsqueeze(-2).unsqueeze(-2)).sum(-1)     # [..., P, n]
    return (Oqb * qa.unsqueeze(-2)).sum(-1)


def apply_lambda2(alpha, w, r, Om):
    """Λ²G on antisymmetric Om [..., P, n, n] for factored G = (I + w rᵀ) diag(alpha).

    Valid ONLY for antisymmetric Om (uses rᵀ M r = 0); see module docstring.
    """
    M = Om * (alpha.unsqueeze(-1) * alpha.unsqueeze(-2)).unsqueeze(-3)
    if w is None:
        return M
    Mr = (M * r.unsqueeze(-2).unsqueeze(-2)).sum(-1)        # [..., P, n]
    return M + wedge(Mr, w.unsqueeze(-2))


def dense_G(alpha, w, r):
    """Materialize (I + w rᵀ) diag(alpha) as [..., n, n]. Tests/chunk boundaries only."""
    D = torch.diag_embed(alpha)
    if w is None:
        return D
    return D + w.unsqueeze(-1) * (r * alpha).unsqueeze(-2)


def apply_lambda2_dense(G, Om):
    """G Om Gᵀ per value channel: G [..., n, n], Om [..., P, n, n]."""
    return G.unsqueeze(-3) @ Om @ G.transpose(-1, -2).unsqueeze(-3)


def pair_index(n):
    """Row/col indices of the packed i<j basis of Λ²R^n, length n(n−1)/2."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def pack(Om, n):
    """Coordinates of antisymmetric Om on the e_i∧e_j (i<j) basis: [..., n(n−1)/2]."""
    idx = pair_index(n)
    return torch.stack([Om[..., i, j] for i, j in idx], dim=-1)


def lambda2_matrix(G):
    """The induced matrix of Λ²G on the packed i<j basis (functorial; tests only)."""
    n = G.shape[-1]
    idx = pair_index(n)
    rows = []
    for kk, ll in idx:
        row = [G[..., kk, i] * G[..., ll, j] - G[..., ll, i] * G[..., kk, j]
               for i, j in idx]
        rows.append(torch.stack(row, dim=-1))
    return torch.stack(rows, dim=-2)


# ---------------------------------------------------------------------------
# Sym²K ⊗ Λ²V channel ("wedge-in-values"). The full exterior square of
# W = V⊗K splits as Λ²W = (Sym²V ⊗ Λ²K) ⊕ (Λ²V ⊗ Sym²K); the transition
# Id_V ⊗ G respects the splitting, so each channel evolves independently and
# the projected scan stays exactly associative. Under a symmetric K-side
# readout q∨q the Λ²K channel vanishes identically, leaving Sym²K ⊗ Λ²V:
# state Xi = ¼ Σ_{r<s} (v_r ∧ v_s) ⊗ (k̃_r ∨ k̃_s), stored [..., P, P, n, n]
# (or with the value pair flattened to one axis, [..., P², n, n]).
# ---------------------------------------------------------------------------

def apply_sym2(alpha, w, r, Xi):
    """Sym²G on symmetric-in-K Xi [..., Q, n, n] for G = (I + w rᵀ) diag(alpha).

    G Σ Gᵀ = M + (Mr)wᵀ + w(Mr)ᵀ + (rᵀMr) wwᵀ with M = (alpha alphaᵀ) ⊙ Σ.
    Unlike the antisymmetric case, rᵀMr ≠ 0 for symmetric M — the quadratic
    wwᵀ term must be kept. Every term is bitwise symmetric in (n, n).
    """
    M = Xi * (alpha.unsqueeze(-1) * alpha.unsqueeze(-2)).unsqueeze(-3)
    if w is None:
        return M
    rr = r.unsqueeze(-2)
    Mr = (M * rr.unsqueeze(-2)).sum(-1)                     # [..., Q, n]
    ww = w.unsqueeze(-2)
    rMr = (Mr * rr).sum(-1, keepdim=True)                   # [..., Q, 1]
    sym = Mr.unsqueeze(-1) * ww.unsqueeze(-2) + ww.unsqueeze(-1) * Mr.unsqueeze(-2)
    return M + sym + rMr.unsqueeze(-1) * (ww.unsqueeze(-1) * ww.unsqueeze(-2))


def wedge_v(X, vv):
    """Value-side wedge of X [..., P, n] with vv [..., P]: [..., P, P, n].

    A_{p p' i} = X_{p i} vv_{p'} − vv_p X_{p' i}; for X = Σ_r v_r ⊗ k̃_r this
    equals Σ_r (v_r ∧ vv)_{p p'} k̃_{r i} — the Λ²V-indexed write coefficients.
    """
    t = X.unsqueeze(-2) * vv.unsqueeze(-2).unsqueeze(-1)    # X_{p i} vv_{p'}
    return t - t.transpose(-3, -2)


def overwrite_inc(u, v, k):
    """(u ∧ v) ⊗ k^{⊗2} with k^{⊗2} := kkᵀ (not the unnormalized ∨ = 2kkᵀ).

    u, v [..., P], k [..., n] -> flattened [..., P·P, n, n], antisym in the
    value pair. Designed additive feature; no BCH ¼.
    """
    P = u.shape[-1]
    W = u.unsqueeze(-1) * v.unsqueeze(-2) - v.unsqueeze(-1) * u.unsqueeze(-2)
    kk = k.unsqueeze(-1) * k.unsqueeze(-2)
    return W.reshape(*W.shape[:-2], P * P, 1, 1) * kk.unsqueeze(-3)


def mixed_contract_xi(Xi, q, b, P):
    """Transient repair frame C = ι_{q⊗b} Ξ ∈ K⊗V.

    Xi: [..., P·P, n, n], q: [..., n], b: [..., P] -> C: [..., P, n]
    C[p,i] = Σ_{p',j} Ξ[p,p',i,j] b[p'] q[j].

    For an overwrite atom (u∧v)⊗k^{⊗2} this is q(k) [(u∧v)b] ⊗ k.
    C is query-conditioned and transient — not written back into S.
    """
    X = Xi.reshape(*Xi.shape[:-3], P, P, Xi.shape[-2], Xi.shape[-1])
    return torch.einsum("...pqij,...q,...j->...pi", X, b, q)


def overwrite_lambda(w, r, k, weight="ones"):
    """Scalar λ on the overwrite increment: 1, or β(rᵀk).

    β(rᵀk) is an address-attenuation proxy: (I − β k rᵀ)k = (1 − β rᵀk)k.
    It is not the magnitude of the erased value e = β S^{dec} r.
    w = −βk so β = −(w·k) for unit k. Paper gdn2 uses w = −k, so β = 1 and
    λ = (b⊙k)ᵀk. w is None (mamba2) → λ = 0 under beta_r.
    """
    ones = torch.ones(k.shape[:-1], dtype=k.dtype, device=k.device)
    if weight == "ones":
        return ones
    if w is None:
        return torch.zeros_like(ones)
    beta = -(w * k).sum(-1)
    return beta * (r * k).sum(-1)


def pair_cross(X, Y):
    """Σ_{r,s} (v_r ∧ v_s) ⊗ (k̃_r ∨ k̃_s) for X = Σ_r v_r⊗k̃_r, Y = Σ_s v_s⊗k̃_s.

    X, Y [..., P, n] -> [..., P, P, n, n]; antisym in the value pair, sym in
    the key pair. Factors through the summed states because the r- and s-sums
    separate: X_{pi}Y_{qj} + X_{pj}Y_{qi} − (p ↔ q).
    """
    t = torch.einsum("...pi,...qj->...pqij", X, Y)
    u = t + t.transpose(-1, -2)
    return u - u.transpose(-4, -3)


# ---------------------------------------------------------------------------
# Dense-G group oracles (tests and chunk stitching). A group element
# g = (G, b, beta) acts on states s = (kappa, Om) per value channel by
#     g·s = (G kappa + b, G Om Gᵀ + beta + ½ (G kappa) ∧ b),
# and composition (later ∘ earlier) is
#     (G2, b2, β2)∘(G1, b1, β1) = (G2 G1, G2 b1 + b2, G2 β1 G2ᵀ + β2 + ½(G2 b1)∧b2).
# Associativity for any G is what makes the chunked scan exact.
# ---------------------------------------------------------------------------

def act(g, s):
    G, b, beta = g
    kappa, Om = s
    Gk = kappa @ G.transpose(-1, -2)
    return Gk + b, apply_lambda2_dense(G, Om) + beta + 0.5 * wedge(Gk, b)


def compose(g2, g1):
    G2, b2, beta2 = g2
    G1, b1, beta1 = g1
    G2b1 = b1 @ G2.transpose(-1, -2)
    return (G2 @ G1,
            G2b1 + b2,
            apply_lambda2_dense(G2, beta1) + beta2 + 0.5 * wedge(G2b1, b2))
