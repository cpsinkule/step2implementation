"""Tests for the Sym²K ⊗ Λ²V ("wedge-in-values") channel.

The keystone is the dense Λ²W oracle: evolve the FULL exterior square of
W = V⊗K with G̃ = I_P ⊗ G and read it with (e_p⊗q2)ᵀ Ω_W (bv⊗q2). The
Λ²K⊗Sym²V channel dies under the symmetric q2 contraction, so this readout
equals the projected-channel scan exactly — constants, projection, and
transition all verified at once.
"""

import pytest
import torch

from src.algebra import apply_sym2, dense_G, wedge
from src.scan_sv import scan_sv_chunked, scan_sv_reference

torch.manual_seed(0)


def rand_inputs(B, L, n, P, family="gdn2", dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)

    def t(*s):
        return torch.randn(*s, generator=g, dtype=torch.float32).to(dtype)

    log_alpha = -0.1 * torch.rand(B, L, n, generator=g).to(dtype)
    if family == "mamba2":
        w = r = None
    else:
        kk = t(B, L, n)
        kk = kk / kk.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        if family == "gdn":
            beta = torch.sigmoid(t(B, L, 1))
            w, r = -beta * kk, kk
        else:
            b = torch.sigmoid(t(B, L, n))
            w, r = -kk, b * kk
    k = t(B, L, n)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    v, q, q2, bv = t(B, L, P), t(B, L, n), t(B, L, n), t(B, L, P)
    return log_alpha, w, r, k, v, q, q2, bv


def dense_w_oracle(log_alpha, w, r, k, v, q, q2, bv):
    """Sequential scan of the FULL Λ²(V⊗K) state, flattened to (P·n)×(P·n)."""
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    alpha = torch.exp(log_alpha)
    S = torch.zeros(B, P * n, dtype=log_alpha.dtype)
    Om = torch.zeros(B, P * n, P * n, dtype=log_alpha.dtype)
    y2s = []
    eyeP = torch.eye(P, dtype=log_alpha.dtype)
    for t in range(L):
        G = dense_G(alpha[:, t], None if w is None else w[:, t],
                    None if r is None else r[:, t])          # [B, n, n]
        Gt = torch.stack([torch.kron(eyeP, G[b]) for b in range(B)])
        GS = (Gt @ S.unsqueeze(-1)).squeeze(-1)
        u = (v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)).reshape(B, P * n)
        Om = Gt @ Om @ Gt.transpose(-1, -2) + 0.5 * wedge(GS, u)
        S = GS + u
        qa_full = q2[:, t]                                    # K-side, used twice
        left = torch.zeros(B, P, P * n, dtype=log_alpha.dtype)
        for p in range(P):
            left[:, p, p * n:(p + 1) * n] = qa_full
        right = (bv[:, t].unsqueeze(-1) * qa_full.unsqueeze(-2)).reshape(B, P * n)
        y2s.append(torch.einsum("bpw,bwu,bu->bp", left, Om, right))
    return torch.stack(y2s, 1)


@pytest.mark.parametrize("family", ["mamba2", "gdn2"])
def test_apply_sym2_matches_dense(family):
    B, n, Q = 3, 5, 4
    la, w, r, *_ = rand_inputs(B, 1, n, 2, family)
    alpha = torch.exp(la[:, 0])
    wt = None if w is None else w[:, 0]
    rt = None if r is None else r[:, 0]
    Sig = torch.randn(B, Q, n, n, dtype=torch.float64)
    Sig = Sig + Sig.transpose(-1, -2)
    G = dense_G(alpha, wt, rt)
    want = G.unsqueeze(-3) @ Sig @ G.transpose(-1, -2).unsqueeze(-3)
    got = apply_sym2(alpha, wt, rt, Sig)
    assert torch.allclose(got, want, atol=1e-12, rtol=1e-12)


def test_apply_sym2_keeps_quadratic_term():
    """rᵀMr ≠ 0 for symmetric M: dropping the wwᵀ term (the Λ² shortcut) is
    WRONG here — regression against copying apply_lambda2's simplification."""
    B, n = 2, 4
    la, w, r, *_ = rand_inputs(B, 1, n, 2, "gdn2", seed=3)
    alpha, wt, rt = torch.exp(la[:, 0]), w[:, 0], r[:, 0]
    Sig = torch.randn(B, 1, n, n, dtype=torch.float64)
    Sig = Sig + Sig.transpose(-1, -2)
    M = Sig * (alpha.unsqueeze(-1) * alpha.unsqueeze(-2)).unsqueeze(-3)
    Mr = (M * rt.unsqueeze(-2).unsqueeze(-2)).sum(-1)
    rMr = (Mr * rt.unsqueeze(-2)).sum(-1)
    assert rMr.abs().max() > 1e-8      # the term genuinely present
    truncated = M + Mr.unsqueeze(-1) * wt.unsqueeze(-2).unsqueeze(-2) \
        + wt.unsqueeze(-2).unsqueeze(-1) * Mr.unsqueeze(-2)
    full = apply_sym2(alpha, wt, rt, Sig)
    assert (full - truncated).abs().max() > 1e-10


@pytest.mark.parametrize("family", ["mamba2", "gdn2"])
def test_reference_matches_dense_w_oracle(family):
    B, L, n, P = 2, 6, 4, 3
    ins = rand_inputs(B, L, n, P, family, seed=1)
    _, y2_ref, _ = scan_sv_reference(*ins)
    y2_dense = dense_w_oracle(*ins)
    assert torch.allclose(y2_ref, y2_dense, atol=1e-11, rtol=1e-9), \
        (y2_ref - y2_dense).abs().max()


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
@pytest.mark.parametrize("L,chunk", [(64, 16), (128, 32), (96, 32)])
def test_chunked_matches_reference(family, L, chunk):
    B, n, P = 2, 8, 4
    ins = rand_inputs(B, L, n, P, family, dtype=torch.float32, seed=2)
    y1r, y2r, (S1r, Xir) = scan_sv_reference(*ins)
    y1c, y2c, (S1c, Xic) = scan_sv_chunked(*ins, chunk=chunk)
    for a, b in ((y1r, y1c), (y2r, y2c), (S1r, S1c), (Xir, Xic)):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_chunk_invariance():
    B, L, n, P = 2, 128, 8, 4
    ins = rand_inputs(B, L, n, P, "gdn2", dtype=torch.float32, seed=4)
    outs = [scan_sv_chunked(*ins, chunk=c)[1] for c in (16, 32, 64)]
    assert torch.allclose(outs[0], outs[1], atol=1e-4)
    assert torch.allclose(outs[0], outs[2], atol=1e-4)


def test_value_order_antisymmetry():
    """G ≡ I, same key both tokens: y2 after two writes ∝ va∧vb, so swapping
    the two tokens negates y2 while y1 (a plain sum) is unchanged."""
    B, n, P = 1, 4, 3
    la = torch.zeros(B, 2, n, dtype=torch.float64)
    k = torch.randn(B, 1, n, dtype=torch.float64).repeat(1, 2, 1)
    q = torch.randn(B, 2, n, dtype=torch.float64)
    q2 = torch.randn(B, 2, n, dtype=torch.float64)
    bv = torch.randn(B, 2, P, dtype=torch.float64)
    v = torch.randn(B, 2, P, dtype=torch.float64)
    y1, y2, _ = scan_sv_reference(la, None, None, k, v, q, q2, bv)
    vs = v.flip(1)
    y1s, y2s, _ = scan_sv_reference(la, None, None, k, vs, q, q2, bv)
    assert torch.allclose(y1[:, -1], y1s[:, -1], atol=1e-12)
    assert torch.allclose(y2[:, -1], -y2s[:, -1], atol=1e-12)
    assert y2[:, -1].abs().max() > 1e-8


def test_carried_state():
    B, L, n, P = 2, 64, 8, 4
    ins = rand_inputs(B, L, n, P, "gdn2", dtype=torch.float32, seed=5)
    _, y2_full, st_full = scan_sv_chunked(*ins, chunk=16)
    half = L // 2
    first = tuple(None if x is None else x[:, :half] for x in ins)
    second = tuple(None if x is None else x[:, half:] for x in ins)
    _, _, st1 = scan_sv_chunked(*first, chunk=16)
    _, y2b, st2 = scan_sv_chunked(*second, state0=st1, chunk=16)
    assert torch.allclose(y2b, y2_full[:, half:], atol=1e-4)
    assert torch.allclose(st2[0], st_full[0], atol=1e-4)
    assert torch.allclose(st2[1], st_full[1], atol=1e-4)


def test_grads_finite_and_checkpoint_equal():
    B, L, n, P = 2, 64, 8, 4
    ins = rand_inputs(B, L, n, P, "gdn2", dtype=torch.float32, seed=6)
    grads = []
    for ckpt in (False, True):
        leaves = tuple(None if x is None else
                       x.clone().detach().requires_grad_(True) for x in ins)
        y1, y2, _ = scan_sv_chunked(*leaves, chunk=16, use_checkpoint=ckpt)
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        gs = [x.grad for x in leaves if x is not None]
        assert all(torch.isfinite(g).all() for g in gs)
        grads.append(gs)
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-5), (g0 - g1).abs().max()


CUDA = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
def test_fused_sv_matches_eager(family):
    B, L, n, P = 3, 64, 16, 8
    ins = rand_inputs(B, L, n, P, family, dtype=torch.float32, seed=7)
    ins = tuple(None if x is None else x.cuda() for x in ins)
    eager = scan_sv_chunked(*ins, chunk=16)
    fused = scan_sv_chunked(*ins, chunk=16, phase_a="fused")
    for a, b in zip((eager[0], eager[1], *eager[2]),
                    (fused[0], fused[1], *fused[2])):
        assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("family", ["mamba2", "gdn2"])
def test_fused_sv_grads_match_eager(family):
    B, L, n, P = 3, 64, 16, 8
    ins = rand_inputs(B, L, n, P, family, dtype=torch.float32, seed=8)
    gsets = []
    for pa in ("eager", "fused"):
        leaves = tuple(None if x is None else
                       x.clone().detach().cuda().requires_grad_(True)
                       for x in ins)
        y1, y2, (S1, Xi) = scan_sv_chunked(*leaves, chunk=16, phase_a=pa)
        (y1.pow(2).sum() + y2.pow(2).sum()
         + S1.pow(2).sum() + Xi.pow(2).sum()).backward()
        gsets.append([x.grad for x in leaves if x is not None])
    for g0, g1 in zip(*gsets):
        rel = (g0 - g1).abs().max() / (g0.abs().max() + g1.abs().max() + 1e-8)
        assert rel < 1e-4, rel


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_sv_odd_p_and_carried_state():
    # P not divisible by the default pair block exercises the pb fallback;
    # carried state exercises non-zero state0 through the fused path
    B, L, n, P = 2, 32, 16, 6
    ins = rand_inputs(B, L, n, P, "gdn2", dtype=torch.float32, seed=9)
    ins = tuple(x.cuda() for x in ins)
    _, y2_full, st_full = scan_sv_chunked(*ins, chunk=16, phase_a="fused")
    half = L // 2
    first = tuple(x[:, :half] for x in ins)
    second = tuple(x[:, half:] for x in ins)
    _, _, st1 = scan_sv_chunked(*first, chunk=16, phase_a="fused")
    _, y2b, st2 = scan_sv_chunked(*second, state0=st1, chunk=16,
                                  phase_a="fused")
    assert torch.allclose(y2b, y2_full[:, half:], atol=1e-4)
    assert torch.allclose(st2[1], st_full[1], atol=1e-4)


def test_block_sym2k_shapes_and_causality():
    from src.block import Backbone
    from src.config import Step2Config
    cfg = Step2Config(d_model=64, n_heads=2, key_dim=8, head_dim=8,
                      gen_width=32, n_blocks=2, chunk=16, deg2_mode="sym2k",
                      gate2_init=0.02, split_norms=True,
                      input_dim=2, out_dim=1)
    torch.manual_seed(0)
    model = Backbone(cfg)
    x = torch.randn(2, 32, 2)
    y = model(x)
    assert y.shape == (2, 32, 1) and torch.isfinite(y).all()
    x2 = x.clone()
    x2[:, 20:] += 1.0                        # perturb the future
    y2 = model(x2)
    assert torch.allclose(y[:, :20], y2[:, :20], atol=1e-5)
