"""Transient repair-frame readout: mixed contraction, tied equivalence, chunks."""
import pytest
import torch

from src.algebra import mixed_contract_xi, overwrite_inc
from src.scan_ow import scan_ow_reference
from src.scan_ow_frame import scan_ow_frame, scan_ow_frame_chunked, scan_ow_frame_reference


def test_mixed_contract_atom_identity():
    """C(q,b) = q(k) [(u∧v)b] ⊗ k for Ξ = (u∧v)⊗k^{⊗2}."""
    B, n, P = 3, 5, 4
    u, v = torch.randn(B, P), torch.randn(B, P)
    k = torch.nn.functional.normalize(torch.randn(B, n), dim=-1)
    q, b = torch.randn(B, n), torch.randn(B, P)
    Xi = overwrite_inc(u, v, k)
    C = mixed_contract_xi(Xi, q, b, P)
    qk = (q * k).sum(-1)
    uvb = u * (v * b).sum(-1, keepdim=True) - v * (u * b).sum(-1, keepdim=True)
    want = qk.view(B, 1, 1) * uvb.unsqueeze(-1) * k.unsqueeze(-2)
    assert torch.allclose(C, want, atol=1e-5), (C - want).abs().max()


def test_transverse_residue_identity():
    """b = v/||v||² ⇒ (u∧v)b = u_⊥v and C = q(k) u_⊥v ⊗ k."""
    B, n, P = 3, 5, 4
    u, v = torch.randn(B, P), torch.randn(B, P)
    k = torch.nn.functional.normalize(torch.randn(B, n), dim=-1)
    q = torch.randn(B, n)
    b = v / v.pow(2).sum(-1, keepdim=True).clamp_min(1e-8)
    uvb = u * (v * b).sum(-1, keepdim=True) - v * (u * b).sum(-1, keepdim=True)
    u_perp = u - (u * v).sum(-1, keepdim=True) / v.pow(2).sum(-1, keepdim=True) * v
    assert torch.allclose(uvb, u_perp, atol=1e-5)
    Xi = overwrite_inc(u, v, k)
    C = mixed_contract_xi(Xi, q, b, P)
    qk = (q * k).sum(-1)
    want = qk.view(B, 1, 1) * u_perp.unsqueeze(-1) * k.unsqueeze(-2)
    assert torch.allclose(C, want, atol=1e-5), (C - want).abs().max()


def test_repair_frame_after_write():
    """S0=ukᵀ, β=1, r_GDN=k, write v: C = q(k) u_⊥v ⊗ k; y² = q(k) r(k) u_⊥v."""
    B, n, P = 2, 4, 3
    k = torch.nn.functional.normalize(torch.randn(B, n), dim=-1)
    u, v = torch.randn(B, P), torch.randn(B, P)
    q = torch.randn(B, n)
    r_query = torch.randn(B, n)
    b = v / v.pow(2).sum(-1, keepdim=True).clamp_min(1e-8)
    S0 = u.unsqueeze(-1) * k.unsqueeze(-2)
    log_a = torch.zeros(B, 1, n)
    w, r = -k.unsqueeze(1), k.unsqueeze(1)
    y1, y2, (_, Xi) = scan_ow_frame_reference(
        log_a, w, r, k.unsqueeze(1), v.unsqueeze(1), q.unsqueeze(1),
        r_query=r_query.unsqueeze(1), bv=b.unsqueeze(1), weight="ones",
        state0=(S0, torch.zeros(B, P * P, n, n)))
    qk = (q * k).sum(-1)
    assert torch.allclose(y1[:, 0], v * qk.unsqueeze(-1), atol=1e-5)
    C = mixed_contract_xi(Xi, q, b, P)
    u_perp = u - (u * v).sum(-1, keepdim=True) / v.pow(2).sum(-1, keepdim=True) * v
    want_C = qk.view(B, 1, 1) * u_perp.unsqueeze(-1) * k.unsqueeze(-2)
    assert torch.allclose(C, want_C, atol=1e-5), (C - want_C).abs().max()
    rk = (r_query * k).sum(-1)
    want_y2 = (qk * rk).unsqueeze(-1) * u_perp
    assert torch.allclose(y2[:, 0], want_y2, atol=1e-5), (y2[:, 0] - want_y2).abs().max()


def _rand_inputs(B, L, n, P, family="gdn2", dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)

    def t(*s):
        return torch.randn(*s, generator=g, dtype=torch.float32).to(dtype)

    log_alpha = -0.1 * torch.rand(B, L, n, generator=g).to(dtype)
    k = t(B, L, n)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    if family == "mamba2":
        w = r = None
    elif family == "gdn":
        beta = torch.sigmoid(t(B, L, 1))
        w, r = -beta * k, k
    else:
        gate = torch.sigmoid(t(B, L, n))
        w, r = -k, gate * k
    v, q, r_query, bv = t(B, L, P), t(B, L, n), t(B, L, n), t(B, L, P)
    return log_alpha, w, r, k, v, q, r_query, bv


@pytest.mark.parametrize("weight", ["ones", "beta_r"])
@pytest.mark.parametrize("use_bv", [False, True])
def test_tied_query_equals_overwrite_reference(weight, use_bv):
    """r_query=q ⇒ scan_ow_frame == scan_ow (strict generalization)."""
    B, L, n, P = 2, 32, 8, 4
    ins = _rand_inputs(B, L, n, P, "gdn2", dtype=torch.float64, seed=11)
    la, w, r, k, v, q, _, bv = ins
    bv_arg = bv if use_bv else None
    kw = dict(weight=weight)
    y1o, y2o, (S1o, Xio) = scan_ow_reference(
        la, w, r, k, v, q, q, bv_arg, **kw)
    y1f, y2f, (S1f, Xif) = scan_ow_frame_reference(
        la, w, r, k, v, q, q, bv_arg, **kw)
    for a, b in ((y1o, y1f), (y2o, y2f), (S1o, S1f), (Xio, Xif)):
        assert torch.allclose(a, b, atol=1e-10, rtol=1e-10), (a - b).abs().max()


def test_distinct_query_signed_weight():
    """Single atom: y² weight is q(k)r(k), including the negative-r case."""
    P = 3
    k = torch.nn.functional.normalize(torch.tensor([0.6, 0.8, 0.0, 0.0]), dim=-1)
    u = torch.tensor([1.0, 0.0, 0.0])
    v = torch.tensor([0.0, 1.0, 0.0])
    q = k.clone()
    r_query = -k.clone()
    b = torch.tensor([0.0, 1.0, 0.0])
    Xi = overwrite_inc(u.unsqueeze(0), v.unsqueeze(0), k.unsqueeze(0))
    C = mixed_contract_xi(Xi, q.unsqueeze(0), b.unsqueeze(0), P)
    y2 = (C * r_query.unsqueeze(0).unsqueeze(-2)).sum(-1)[0]
    qk, rk = (q * k).sum(), (r_query * k).sum()
    assert qk > 0 and rk < 0
    uvb = u * (v * b).sum() - v * (u * b).sum()
    want = (qk * rk) * uvb
    assert torch.allclose(y2, want, atol=1e-6)
    assert (y2 * (qk * qk * uvb)).sum() < 0


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
@pytest.mark.parametrize("weight", ["ones", "beta_r"])
@pytest.mark.parametrize("L,chunk", [(64, 16), (128, 32), (96, 32)])
def test_chunked_matches_reference(family, weight, L, chunk):
    if family == "mamba2" and weight == "beta_r":
        pytest.skip("dead grade-2 path")
    B, n, P = 2, 8, 4
    ins = _rand_inputs(B, L, n, P, family, dtype=torch.float32, seed=2)
    kw = dict(weight=weight)
    y1r, y2r, (S1r, Xir) = scan_ow_frame_reference(*ins, **kw)
    y1c, y2c, (S1c, Xic) = scan_ow_frame_chunked(*ins, chunk=chunk, **kw)
    for a, b in ((y1r, y1c), (y2r, y2c), (S1r, S1c), (Xir, Xic)):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_chunked_y1_as_b_matches_reference():
    B, L, n, P = 2, 64, 8, 4
    ins = _rand_inputs(B, L, n, P, "gdn2", dtype=torch.float32, seed=3)
    la, w, r, k, v, q, r_query, _ = ins
    y1r, y2r, _ = scan_ow_frame_reference(
        la, w, r, k, v, q, r_query, None, weight="ones")
    y1c, y2c, _ = scan_ow_frame_chunked(
        la, w, r, k, v, q, r_query, None, chunk=16, weight="ones")
    assert torch.allclose(y1r, y1c, atol=1e-4)
    assert torch.allclose(y2r, y2c, atol=1e-4)


def test_chunk_invariance():
    ins = _rand_inputs(2, 128, 8, 4, "gdn2", dtype=torch.float32, seed=4)
    outs = [scan_ow_frame_chunked(*ins, chunk=c, weight="ones")[1]
            for c in (16, 32, 64)]
    assert torch.allclose(outs[0], outs[1], atol=1e-4)
    assert torch.allclose(outs[0], outs[2], atol=1e-4)


def test_carried_state():
    ins = _rand_inputs(2, 64, 8, 4, "gdn2", dtype=torch.float32, seed=5)
    _, y2_full, st_full = scan_ow_frame_chunked(*ins, chunk=16, weight="ones")
    half = 32
    first = tuple(None if x is None else x[:, :half] for x in ins)
    second = tuple(None if x is None else x[:, half:] for x in ins)
    _, _, st1 = scan_ow_frame_chunked(*first, chunk=16, weight="ones")
    _, y2b, st2 = scan_ow_frame_chunked(*second, state0=st1, chunk=16,
                                        weight="ones")
    assert torch.allclose(y2b, y2_full[:, half:], atol=1e-4)
    assert torch.allclose(st2[0], st_full[0], atol=1e-4)
    assert torch.allclose(st2[1], st_full[1], atol=1e-4)


def test_reference_chunked_grads_match():
    ins = _rand_inputs(2, 64, 8, 4, "gdn2", dtype=torch.float32, seed=6)
    grads = []
    for impl in ("reference", "chunked"):
        leaves = tuple(None if x is None else
                       x.clone().detach().requires_grad_(True) for x in ins)
        y1, y2, _ = scan_ow_frame(*leaves, impl=impl, chunk=16, weight="ones")
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        gs = [x.grad for x in leaves if x is not None]
        assert all(torch.isfinite(g).all() for g in gs)
        grads.append(gs)
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-4, rtol=1e-4), (g0 - g1).abs().max()


def test_checkpoint_grads_match():
    ins = _rand_inputs(2, 64, 8, 4, "gdn2", dtype=torch.float32, seed=6)
    grads = []
    for ckpt in (False, True):
        leaves = tuple(None if x is None else
                       x.clone().detach().requires_grad_(True) for x in ins)
        y1, y2, _ = scan_ow_frame_chunked(*leaves, chunk=16, use_checkpoint=ckpt,
                                          weight="ones")
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        gs = [x.grad for x in leaves if x is not None]
        assert all(torch.isfinite(g).all() for g in gs)
        grads.append(gs)
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-5), (g0 - g1).abs().max()


def test_mixer_wiring_and_tied_init():
    from src.block import Backbone
    from src.config import Step2Config
    common = dict(d_model=64, n_heads=2, key_dim=8, head_dim=8, gen_width=32,
                  n_blocks=2, chunk=16, deg2_mode="overwrite_frame",
                  gate2_init=0.02, split_norms=True, input_dim=2, out_dim=1)
    learned = Backbone(Step2Config(**common, frame_r="learned", frame_b="y1"))
    tied = Backbone(Step2Config(**common, frame_r="tied", frame_b="y1"))
    both = Backbone(Step2Config(**common, frame_r="learned", frame_b="learned"))
    mix_l = learned.blocks[0].mixer
    mix_t = tied.blocks[0].mixer
    mix_b = both.blocks[0].mixer
    assert hasattr(mix_l, "q2_proj") and not hasattr(mix_l, "b_proj")
    assert not hasattr(mix_t, "q2_proj") and not hasattr(mix_t, "b_proj")
    assert hasattr(mix_b, "q2_proj") and hasattr(mix_b, "b_proj")
    assert torch.equal(mix_l.q2_proj.weight, mix_l.q_proj.weight)
    assert mix_l.q2_proj.weight is not mix_l.q_proj.weight
    x = torch.randn(2, 32, 2)
    y = learned(x)
    assert y.shape == (2, 32, 1) and torch.isfinite(y).all()
    x2 = x.clone()
    x2[:, 20:] += 1.0
    assert torch.allclose(learned(x)[:, :20], learned(x2)[:, :20], atol=1e-5)
    yc = both(x)
    assert yc.shape == (2, 32, 1) and torch.isfinite(yc).all()
    y.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all()
               for p in learned.parameters())


def test_config_rejects_overwrite_frame_mamba2_beta_r():
    from src.config import Step2Config
    with pytest.raises(ValueError, match="dead grade-2"):
        Step2Config(family="mamba2", deg2_mode="overwrite_frame",
                    overwrite_weight="beta_r", input_dim=2, out_dim=1)
    ok = Step2Config(family="mamba2", deg2_mode="overwrite_frame",
                     overwrite_weight="ones", input_dim=2, out_dim=1)
    assert ok.overwrite_weight == "ones"


CUDA = torch.cuda.is_available()


def _cuda_ins(*args, **kw):
    ins = _rand_inputs(*args, **kw)
    return tuple(None if x is None else x.cuda() for x in ins)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("family,weight", [
    ("gdn2", "ones"), ("gdn2", "beta_r"),
    ("mamba2", "ones"), ("gdn", "ones"),
])
def test_fused_ow_frame_matches_eager(family, weight):
    B, L, n, P = 3, 64, 16, 8
    ins = _cuda_ins(B, L, n, P, family, dtype=torch.float32, seed=7)
    eager = scan_ow_frame_chunked(*ins, chunk=16, weight=weight)
    fused = scan_ow_frame_chunked(*ins, chunk=16, weight=weight,
                                  phase_a="fused")
    for a, b in zip((eager[0], eager[1], *eager[2]),
                    (fused[0], fused[1], *fused[2])):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("family,weight", [("gdn2", "ones"), ("gdn2", "beta_r"),
                                           ("mamba2", "ones")])
def test_fused_ow_frame_grads_match_eager(family, weight):
    B, L, n, P = 2, 64, 16, 8
    ins = _rand_inputs(B, L, n, P, family, dtype=torch.float32, seed=8)
    gsets = []
    for pa in ("eager", "fused"):
        leaves = tuple(None if x is None else
                       x.clone().detach().cuda().requires_grad_(True)
                       for x in ins)
        y1, y2, (S1, Xi) = scan_ow_frame_chunked(
            *leaves, chunk=16, weight=weight, phase_a=pa)
        (y1.pow(2).sum() + y2.pow(2).sum()
         + S1.pow(2).sum() + Xi.pow(2).sum()).backward()
        gsets.append([x.grad for x in leaves if x is not None])
    for g0, g1 in zip(*gsets):
        rel = (g0 - g1).abs().max() / (g0.abs().max() + g1.abs().max() + 1e-8)
        assert rel < 1e-4, rel


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_backward_matches_recompute():
    import src.fused_ow_frame as fused_ow_frame
    B, L, n, P = 2, 64, 16, 8
    ins = _cuda_ins(B, L, n, P, "gdn2", dtype=torch.float32, seed=10)

    def run():
        leaves = tuple(None if x is None else
                       x.clone().detach().requires_grad_(True) for x in ins)
        y1, y2, _ = scan_ow_frame_chunked(*leaves, chunk=16, weight="ones",
                                          phase_a="fused")
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        return [x.grad for x in leaves if x is not None]

    fused_ow_frame.FUSED_OW_FRAME_BACKWARD = True
    g_fused = run()
    fused_ow_frame.FUSED_OW_FRAME_BACKWARD = False
    g_re = run()
    fused_ow_frame.FUSED_OW_FRAME_BACKWARD = True
    for a, b in zip(g_fused, g_re):
        rel = (a - b).abs().max() / (a.abs().max() + b.abs().max() + 1e-8)
        assert rel < 1e-4, rel


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_y1_as_b():
    B, L, n, P = 2, 64, 16, 8
    ins = _cuda_ins(B, L, n, P, "gdn2", dtype=torch.float32, seed=3)
    la, w, r, k, v, q, r_query, _ = ins
    y1e, y2e, _ = scan_ow_frame_chunked(
        la, w, r, k, v, q, r_query, None, chunk=16, weight="ones")
    y1f, y2f, _ = scan_ow_frame_chunked(
        la, w, r, k, v, q, r_query, None, chunk=16, weight="ones",
        phase_a="fused")
    assert torch.allclose(y1e, y1f, atol=1e-4)
    assert torch.allclose(y2e, y2f, atol=1e-4)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_tied_matches_overwrite():
    """r_query=q: fused frame y² equals fused overwrite y²."""
    from src.scan_ow import scan_ow_chunked
    B, L, n, P = 2, 64, 16, 8
    ins = _cuda_ins(B, L, n, P, "gdn2", dtype=torch.float32, seed=12)
    la, w, r, k, v, q, _, bv = ins
    y1o, y2o, _ = scan_ow_chunked(
        la, w, r, k, v, q, q, bv, chunk=16, weight="ones", phase_a="fused")
    y1f, y2f, _ = scan_ow_frame_chunked(
        la, w, r, k, v, q, q, bv, chunk=16, weight="ones", phase_a="fused")
    assert torch.allclose(y1o, y1f, atol=1e-4)
    assert torch.allclose(y2o, y2f, atol=1e-4)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_odd_p_and_carried_state():
    B, L, n, P = 2, 32, 16, 6
    ins = _cuda_ins(B, L, n, P, "gdn2", dtype=torch.float32, seed=9)
    _, y2_full, st_full = scan_ow_frame_chunked(
        *ins, chunk=16, weight="ones", phase_a="fused")
    half = L // 2
    first = tuple(None if x is None else x[:, :half] for x in ins)
    second = tuple(None if x is None else x[:, half:] for x in ins)
    _, _, st1 = scan_ow_frame_chunked(*first, chunk=16, weight="ones",
                                      phase_a="fused")
    _, y2b, st2 = scan_ow_frame_chunked(*second, state0=st1, chunk=16,
                                        weight="ones", phase_a="fused")
    assert torch.allclose(y2b, y2_full[:, half:], atol=1e-4)
    assert torch.allclose(st2[1], st_full[1], atol=1e-4)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_fallback_n8():
    ins = _cuda_ins(2, 64, 8, 4, "gdn2", dtype=torch.float32, seed=25)
    y1b, y2b, _ = scan_ow_frame(*ins, impl="fused", chunk=16, weight="ones")
    y1e, y2e, _ = scan_ow_frame(*ins, impl="chunked", chunk=16, weight="ones")
    assert torch.allclose(y1b, y1e, atol=1e-5)
    assert torch.allclose(y2b, y2e, atol=1e-5)


def _fused_ow_frame_grad_rel(monkeypatch, atomic_env=None, deterministic=False):
    if atomic_env is not None:
        monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", atomic_env)
    else:
        monkeypatch.delenv("STEP2_OW_ATOMIC_GRADS", raising=False)
    ins = _rand_inputs(2, 64, 16, 8, "gdn2", dtype=torch.float32, seed=8)
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
        gsets = []
        for pa in ("eager", "fused"):
            leaves = tuple(None if x is None else
                           x.clone().detach().cuda().requires_grad_(True)
                           for x in ins)
            y1, y2, (S1, Xi) = scan_ow_frame_chunked(
                *leaves, chunk=16, weight="ones", phase_a=pa)
            (y1.pow(2).sum() + y2.pow(2).sum()
             + S1.pow(2).sum() + Xi.pow(2).sum()).backward()
            gsets.append([x.grad for x in leaves if x is not None])
        rels = [(a - b).abs().max() / (a.abs().max() + b.abs().max() + 1e-8)
                for a, b in zip(*gsets)]
        return max(rels)
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=True)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_grads_atomic(monkeypatch):
    assert _fused_ow_frame_grad_rel(monkeypatch) < 1e-4


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_grads_deterministic_buffers(monkeypatch):
    assert _fused_ow_frame_grad_rel(monkeypatch, atomic_env="0") < 1e-4


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_grads_torch_deterministic(monkeypatch):
    assert _fused_ow_frame_grad_rel(monkeypatch, deterministic=True) < 1e-4


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_frame_p8_checkpoint_bc_grads(monkeypatch):
    """P=8: checkpoint rematerializes B/C only; grads match no-checkpoint.

    Deterministic buffers: with atomicAdd grads, even two identical
    backwards differ at fp32 rounding (~1e-3 abs on O(1e2) grads)."""
    monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", "0")
    ins = _rand_inputs(2, 64, 16, 8, "gdn2", dtype=torch.float32, seed=14)
    grads = []
    for ckpt in (False, True):
        leaves = tuple(None if x is None else
                       x.clone().detach().cuda().requires_grad_(True)
                       for x in ins)
        y1, y2, _ = scan_ow_frame_chunked(*leaves, chunk=16, weight="ones",
                                          phase_a="fused", use_checkpoint=ckpt)
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        grads.append([x.grad for x in leaves if x is not None])
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-5), (g0 - g1).abs().max()
