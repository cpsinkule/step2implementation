"""Overwrite-residue scan: mechanism identity, prefixes, chunked = reference."""
import pytest
import torch

from src.algebra import overwrite_inc, overwrite_lambda
from src.scan_ow import scan_ow, scan_ow_chunked, scan_ow_reference


def test_overwrite_inc_layout():
    u = torch.tensor([[1.0, 0.0, 0.0]])
    v = torch.tensor([[0.0, 1.0, 0.0]])
    k = torch.tensor([[0.6, 0.8]])
    X = overwrite_inc(u, v, k)                              # [1, 9, 2, 2]
    W = X.reshape(1, 3, 3, 2, 2)
    assert torch.allclose(W[0, 0, 1], k[0, :, None] * k[0, None, :])
    assert torch.allclose(W[0, 1, 0], -k[0, :, None] * k[0, None, :])
    assert torch.allclose(W[0, 0, 0], torch.zeros(2, 2))


def test_overwrite_lambda_beta_r_and_mamba2():
    k = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    beta = torch.tensor([0.5, 1.0, 0.25])
    r = k
    w = -beta.unsqueeze(-1) * k
    lam = overwrite_lambda(w, r, k, "beta_r")
    assert torch.allclose(lam, beta * (r * k).sum(-1))
    assert torch.allclose(overwrite_lambda(None, None, k, "beta_r"),
                          torch.zeros(3))
    assert torch.allclose(overwrite_lambda(w, r, k, "ones"), torch.ones(3))


def test_mechanism_identity_perp_recovery():
    """D=I, r=k, β=1: y² = ||v||² u_⊥v. The whole hypothesis in one assert."""
    B, n, P = 2, 4, 3
    k = torch.nn.functional.normalize(torch.randn(B, n), dim=-1)
    u = torch.randn(B, P)
    v = torch.randn(B, P)
    S0 = u.unsqueeze(-1) * k.unsqueeze(-2)                  # u kᵀ
    log_a = torch.zeros(B, 1, n)
    w = -k.unsqueeze(1)
    r = k.unsqueeze(1)
    kk = k.unsqueeze(1)
    vv = v.unsqueeze(1)
    q = k.unsqueeze(1)                                      # so y¹ = S k
    y1, y2, (S1, _) = scan_ow_reference(
        log_a, w, r, kk, vv, q, q2=q, bv=None, weight="ones",
        state0=(S0, torch.zeros(B, P * P, n, n)))
    assert torch.allclose(y1[:, 0], v, atol=1e-6)
    Sk = (S1 * k.unsqueeze(-2)).sum(-1)
    assert torch.allclose(Sk, v, atol=1e-6)
    v2 = (v * v).sum(-1, keepdim=True)
    uv = (u * v).sum(-1, keepdim=True)
    want = v2 * u - uv * v
    assert torch.allclose(y2[:, 0], want, atol=1e-5), (y2[:, 0] - want).abs().max()


def test_probe_is_sdec_k_not_gsk():
    """β=0.5, r=k, D=I: S^{dec}k = u but GSk = 0.5u. Increment must use u."""
    B, n, P = 1, 3, 2
    k = torch.nn.functional.normalize(torch.randn(B, n), dim=-1)
    u = torch.randn(B, P)
    v = torch.randn(B, P)
    S0 = u.unsqueeze(-1) * k.unsqueeze(-2)
    log_a = torch.zeros(B, 1, n)
    w = -0.5 * k.unsqueeze(1)
    r = k.unsqueeze(1)
    # b = v (not y¹): after a partial erase y¹ = 0.5u+v, which would confound
    # the increment check. B = u∧v iff the probe was S^{dec}k, not GSk.
    _, y2, _ = scan_ow_reference(
        log_a, w, r, k.unsqueeze(1), v.unsqueeze(1), k.unsqueeze(1),
        q2=k.unsqueeze(1), bv=v.unsqueeze(1), weight="ones",
        state0=(S0, torch.zeros(B, P * P, n, n)))
    v2 = (v * v).sum(-1, keepdim=True)
    uv = (u * v).sum(-1, keepdim=True)
    want = v2 * u - uv * v                                  # uses full u, not 0.5u
    half = 0.5 * want
    assert torch.allclose(y2[:, 0], want, atol=1e-5)
    assert (y2[:, 0] - half).abs().max() > 1e-4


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
        b = torch.sigmoid(t(B, L, n))
        w, r = -k, b * k
    v, q, q2, bv = t(B, L, P), t(B, L, n), t(B, L, n), t(B, L, P)
    return log_alpha, w, r, k, v, q, q2, bv


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
@pytest.mark.parametrize("weight", ["ones", "beta_r"])
@pytest.mark.parametrize("L,chunk", [(64, 16), (128, 32), (96, 32)])
def test_chunked_matches_reference(family, weight, L, chunk):
    B, n, P = 2, 8, 4
    ins = _rand_inputs(B, L, n, P, family, dtype=torch.float32, seed=2)
    kw = dict(weight=weight)
    y1r, y2r, (S1r, Xir) = scan_ow_reference(*ins, **kw)
    y1c, y2c, (S1c, Xic) = scan_ow_chunked(*ins, chunk=chunk, **kw)
    for a, b in ((y1r, y1c), (y2r, y2c), (S1r, S1c), (Xir, Xic)):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_chunked_y1_as_b_matches_reference():
    B, L, n, P = 2, 64, 8, 4
    ins = _rand_inputs(B, L, n, P, "gdn2", dtype=torch.float32, seed=3)
    la, w, r, k, v, q, q2, _ = ins
    y1r, y2r, _ = scan_ow_reference(la, w, r, k, v, q, q, None, weight="ones")
    y1c, y2c, _ = scan_ow_chunked(la, w, r, k, v, q, q, None, chunk=16,
                                  weight="ones")
    assert torch.allclose(y1r, y1c, atol=1e-4)
    assert torch.allclose(y2r, y2c, atol=1e-4)


def test_chunk_invariance():
    ins = _rand_inputs(2, 128, 8, 4, "gdn2", dtype=torch.float32, seed=4)
    outs = [scan_ow_chunked(*ins, chunk=c, weight="ones")[1] for c in (16, 32, 64)]
    assert torch.allclose(outs[0], outs[1], atol=1e-4)
    assert torch.allclose(outs[0], outs[2], atol=1e-4)


def test_carried_state():
    ins = _rand_inputs(2, 64, 8, 4, "gdn2", dtype=torch.float32, seed=5)
    _, y2_full, st_full = scan_ow_chunked(*ins, chunk=16, weight="ones")
    half = 32
    first = tuple(None if x is None else x[:, :half] for x in ins)
    second = tuple(None if x is None else x[:, half:] for x in ins)
    _, _, st1 = scan_ow_chunked(*first, chunk=16, weight="ones")
    _, y2b, st2 = scan_ow_chunked(*second, state0=st1, chunk=16, weight="ones")
    assert torch.allclose(y2b, y2_full[:, half:], atol=1e-4)
    assert torch.allclose(st2[0], st_full[0], atol=1e-4)
    assert torch.allclose(st2[1], st_full[1], atol=1e-4)


def test_checkpoint_grads_match():
    ins = _rand_inputs(2, 64, 8, 4, "gdn2", dtype=torch.float32, seed=6)
    grads = []
    for ckpt in (False, True):
        leaves = tuple(None if x is None else
                       x.clone().detach().requires_grad_(True) for x in ins)
        y1, y2, _ = scan_ow_chunked(*leaves, chunk=16, use_checkpoint=ckpt,
                                    weight="ones")
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        gs = [x.grad for x in leaves if x is not None]
        assert all(torch.isfinite(g).all() for g in gs)
        grads.append(gs)
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-5), (g0 - g1).abs().max()


def test_mixer_believed_vs_control():
    from src.block import Backbone
    from src.config import Step2Config
    common = dict(d_model=64, n_heads=2, key_dim=8, head_dim=8, gen_width=32,
                  n_blocks=2, chunk=16, deg2_mode="overwrite",
                  gate2_init=0.02, split_norms=True, input_dim=2, out_dim=1)
    believed = Backbone(Step2Config(**common, overwrite_q="tied",
                                    overwrite_b="y1"))
    control = Backbone(Step2Config(**common, overwrite_q="learned",
                                   overwrite_b="learned"))
    mix_b = believed.blocks[0].mixer
    mix_c = control.blocks[0].mixer
    assert not hasattr(mix_b, "q2_proj") and not hasattr(mix_b, "b_proj")
    assert hasattr(mix_c, "q2_proj") and hasattr(mix_c, "b_proj")
    x = torch.randn(2, 32, 2)
    y = believed(x)
    assert y.shape == (2, 32, 1) and torch.isfinite(y).all()
    x2 = x.clone()
    x2[:, 20:] += 1.0
    assert torch.allclose(believed(x)[:, :20], believed(x2)[:, :20], atol=1e-5)
    yc = control(x)
    assert yc.shape == (2, 32, 1) and torch.isfinite(yc).all()


def test_config_rejects_overwrite_mamba2_beta_r():
    from src.config import Step2Config
    with pytest.raises(ValueError, match="dead grade-2"):
        Step2Config(family="mamba2", deg2_mode="overwrite",
                    overwrite_weight="beta_r", input_dim=2, out_dim=1)
    ok = Step2Config(family="mamba2", deg2_mode="overwrite",
                     overwrite_weight="ones", input_dim=2, out_dim=1)
    assert ok.overwrite_weight == "ones"


def test_full_erase_kills_same_address_residue():
    """Current transport policy, not a correctness lock: after a write at k,
    a later full erase (D=I, r=k, β=1) at the same k maps k^{⊗2} → 0 under
    Sym²G, so the old (u∧v) residue is gone. Decay-only transport would
    keep it; this test fails if that flag is added without updating here.
    """
    B, n, P = 2, 4, 3
    k = torch.nn.functional.normalize(torch.randn(B, n), dim=-1)
    u, v, v2 = torch.randn(B, P), torch.randn(B, P), torch.randn(B, P)
    S0 = u.unsqueeze(-1) * k.unsqueeze(-2)
    Xi0 = torch.zeros(B, P * P, n, n)
    log_a = torch.zeros(B, 1, n)
    w, r = -k.unsqueeze(1), k.unsqueeze(1)
    kk = k.unsqueeze(1)
    y1, y2, (S1, Xi1) = scan_ow_reference(
        log_a, w, r, kk, v.unsqueeze(1), kk, q2=kk, bv=None, weight="ones",
        state0=(S0, Xi0))
    assert torch.allclose(y1[:, 0], v, atol=1e-6)
    v2n = (v * v).sum(-1, keepdim=True)
    uv = (u * v).sum(-1, keepdim=True)
    assert torch.allclose(y2[:, 0], v2n * u - uv * v, atol=1e-5)
    assert Xi1.abs().max() > 1e-4

    y1b, y2b, _ = scan_ow_reference(
        log_a, w, r, kk, v2.unsqueeze(1), kk, q2=kk, bv=None, weight="ones",
        state0=(S1, Xi1))
    assert torch.allclose(y1b[:, 0], v2, atol=1e-6)
    vv2 = (v * v2).sum(-1, keepdim=True)
    v2sq = (v2 * v2).sum(-1, keepdim=True)
    want_full = v2sq * v - vv2 * v2                         # old u is gone
    uv2 = (u * v2).sum(-1, keepdim=True)
    want_decay = want_full + vv2 * u - uv2 * v              # would keep u∧v
    assert torch.allclose(y2b[:, 0], want_full, atol=1e-5), (
        y2b[:, 0] - want_full).abs().max()
    assert (y2b[:, 0] - want_decay).abs().max() > 1e-3


CUDA = torch.cuda.is_available()


def _cuda_ins(*args, **kw):
    ins = _rand_inputs(*args, **kw)
    return tuple(None if x is None else x.cuda() for x in ins)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("family,weight", [
    ("gdn2", "ones"), ("gdn2", "beta_r"),
    ("mamba2", "ones"), ("gdn", "ones"),
])
def test_fused_ow_matches_eager(family, weight):
    B, L, n, P = 3, 64, 16, 8
    ins = _cuda_ins(B, L, n, P, family, dtype=torch.float32, seed=7)
    eager = scan_ow_chunked(*ins, chunk=16, weight=weight)
    fused = scan_ow_chunked(*ins, chunk=16, weight=weight, phase_a="fused")
    for a, b in zip((eager[0], eager[1], *eager[2]),
                    (fused[0], fused[1], *fused[2])):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("family,weight", [("gdn2", "ones"), ("gdn2", "beta_r"),
                                           ("mamba2", "ones")])
def test_fused_ow_grads_match_eager(family, weight):
    B, L, n, P = 2, 64, 16, 8
    ins = _rand_inputs(B, L, n, P, family, dtype=torch.float32, seed=8)
    gsets = []
    for pa in ("eager", "fused"):
        leaves = tuple(None if x is None else
                       x.clone().detach().cuda().requires_grad_(True)
                       for x in ins)
        y1, y2, (S1, Xi) = scan_ow_chunked(*leaves, chunk=16, weight=weight,
                                           phase_a=pa)
        (y1.pow(2).sum() + y2.pow(2).sum()
         + S1.pow(2).sum() + Xi.pow(2).sum()).backward()
        gsets.append([x.grad for x in leaves if x is not None])
    for g0, g1 in zip(*gsets):
        rel = (g0 - g1).abs().max() / (g0.abs().max() + g1.abs().max() + 1e-8)
        assert rel < 1e-4, rel


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_backward_matches_recompute():
    import src.fused_ow as fused_ow
    B, L, n, P = 2, 64, 16, 8
    ins = _cuda_ins(B, L, n, P, "gdn2", dtype=torch.float32, seed=10)

    def run():
        leaves = tuple(None if x is None else
                       x.clone().detach().requires_grad_(True) for x in ins)
        y1, y2, _ = scan_ow_chunked(*leaves, chunk=16, weight="ones",
                                    phase_a="fused")
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        return [x.grad for x in leaves if x is not None]

    fused_ow.FUSED_OW_BACKWARD = True
    g_fused = run()
    fused_ow.FUSED_OW_BACKWARD = False
    g_re = run()
    fused_ow.FUSED_OW_BACKWARD = True
    for a, b in zip(g_fused, g_re):
        rel = (a - b).abs().max() / (a.abs().max() + b.abs().max() + 1e-8)
        assert rel < 1e-4, rel


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_y1_as_b():
    B, L, n, P = 2, 64, 16, 8
    ins = _cuda_ins(B, L, n, P, "gdn2", dtype=torch.float32, seed=3)
    la, w, r, k, v, q, q2, _ = ins
    y1e, y2e, _ = scan_ow_chunked(la, w, r, k, v, q, q, None, chunk=16,
                                  weight="ones")
    y1f, y2f, _ = scan_ow_chunked(la, w, r, k, v, q, q, None, chunk=16,
                                  weight="ones", phase_a="fused")
    assert torch.allclose(y1e, y1f, atol=1e-4)
    assert torch.allclose(y2e, y2f, atol=1e-4)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_odd_p_and_carried_state():
    B, L, n, P = 2, 32, 16, 6
    ins = _cuda_ins(B, L, n, P, "gdn2", dtype=torch.float32, seed=9)
    _, y2_full, st_full = scan_ow_chunked(*ins, chunk=16, weight="ones",
                                          phase_a="fused")
    half = L // 2
    first = tuple(None if x is None else x[:, :half] for x in ins)
    second = tuple(None if x is None else x[:, half:] for x in ins)
    _, _, st1 = scan_ow_chunked(*first, chunk=16, weight="ones",
                                phase_a="fused")
    _, y2b, st2 = scan_ow_chunked(*second, state0=st1, chunk=16,
                                  weight="ones", phase_a="fused")
    assert torch.allclose(y2b, y2_full[:, half:], atol=1e-4)
    assert torch.allclose(st2[1], st_full[1], atol=1e-4)


def test_ow_bwd_nsplit_env_override(monkeypatch):
    """Scratch helper: env cap forces a split; a large cap does not."""
    from src.fused_ow import _ow_bwd_alloc_bytes, _ow_bwd_nsplit
    # overwrite-frame LM cell: B*H=512, NC=4, C=128, P=8, N=16
    est_det = _ow_bwd_alloc_bytes(512, 4, 128, 8, 16, atomic=False)
    est_atm = _ow_bwd_alloc_bytes(512, 4, 128, 8, 16, atomic=True)
    assert 3e9 < est_det < 5e9
    assert est_atm < est_det
    monkeypatch.setenv("STEP2_OW_SCRATCH_GB", "0.5")
    assert _ow_bwd_nsplit(512, 4, 128, 8, 16, "cpu") >= 2
    monkeypatch.setenv("STEP2_OW_SCRATCH_GB", "16")
    assert _ow_bwd_nsplit(512, 4, 128, 8, 16, "cpu") == 1
    # old 1.5 GB default would have split the deterministic-buffer cell
    monkeypatch.setenv("STEP2_OW_SCRATCH_GB", "1.5")
    monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", "0")
    assert _ow_bwd_nsplit(512, 4, 128, 8, 16, "cpu") >= 2


def test_ow_use_atomic_grads_selector(monkeypatch):
    from src.fused_ow import _ow_use_atomic_grads
    monkeypatch.delenv("STEP2_OW_ATOMIC_GRADS", raising=False)
    assert _ow_use_atomic_grads() is True
    monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", "0")
    assert _ow_use_atomic_grads() is False
    monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", "1")
    assert _ow_use_atomic_grads() is True
    monkeypatch.delenv("STEP2_OW_ATOMIC_GRADS", raising=False)
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert _ow_use_atomic_grads() is False
        torch.use_deterministic_algorithms(False)
        assert _ow_use_atomic_grads() is True
    finally:
        torch.use_deterministic_algorithms(prev)


def test_ow_launch_config(monkeypatch):
    from src.fused_ow import _ow_launch_config
    monkeypatch.delenv("STEP2_OW_PB", raising=False)
    monkeypatch.delenv("STEP2_OW_WARPS", raising=False)
    pb, pair_w, keys_w = _ow_launch_config(8)
    assert pb == 2 and pair_w == 8 and keys_w == 4
    monkeypatch.setenv("STEP2_OW_PB", "4")
    monkeypatch.setenv("STEP2_OW_WARPS", "4")
    pb, pair_w, keys_w = _ow_launch_config(8)
    assert pb == 4 and pair_w == 4
    # P=6 is not divisible by 4 → shrinks to 2
    assert _ow_launch_config(6)[0] == 2


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_fallback_n8():
    ins = _cuda_ins(2, 64, 8, 4, "gdn2", dtype=torch.float32, seed=25)
    y1b, y2b, _ = scan_ow(*ins, impl="fused", chunk=16, weight="ones")
    y1e, y2e, _ = scan_ow(*ins, impl="chunked", chunk=16, weight="ones")
    assert torch.allclose(y1b, y1e, atol=1e-5)
    assert torch.allclose(y2b, y2e, atol=1e-5)


def _fused_ow_grad_rel(monkeypatch, atomic_env=None, deterministic=False):
    from src.scan_ow import scan_ow_chunked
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
            y1, y2, (S1, Xi) = scan_ow_chunked(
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
def test_fused_ow_grads_atomic(monkeypatch):
    assert _fused_ow_grad_rel(monkeypatch) < 1e-4


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_grads_deterministic_buffers(monkeypatch):
    assert _fused_ow_grad_rel(monkeypatch, atomic_env="0") < 1e-4


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_grads_torch_deterministic(monkeypatch):
    assert _fused_ow_grad_rel(monkeypatch, deterministic=True) < 1e-4


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fused_ow_p8_checkpoint_bc_grads(monkeypatch):
    """P=8: checkpoint rematerializes B/C only; grads match no-checkpoint.

    Deterministic buffers: with atomicAdd grads, even two identical
    backwards differ at fp32 rounding (~1e-3 abs on O(1e2) grads)."""
    from src.scan_ow import scan_ow_chunked
    monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", "0")
    ins = _rand_inputs(2, 64, 16, 8, "gdn2", dtype=torch.float32, seed=14)
    grads = []
    for ckpt in (False, True):
        leaves = tuple(None if x is None else
                       x.clone().detach().cuda().requires_grad_(True)
                       for x in ins)
        y1, y2, _ = scan_ow_chunked(*leaves, chunk=16, weight="ones",
                                    phase_a="fused", use_checkpoint=ckpt)
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        grads.append([x.grad for x in leaves if x is not None])
    for g0, g1 in zip(*grads):
        assert torch.allclose(g0, g1, atol=1e-5), (g0 - g1).abs().max()
