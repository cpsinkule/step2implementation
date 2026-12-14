"""Test 1 arms (A1 centred write, A2 value-side decay, A3 both).

fp64 identities: each arm equals the GDN2 baseline at its neutral setting,
and the sequential and chunked paths agree. fp32 fused-kernel checks at the
repo's usual 1e-4.
"""
import math

import pytest
import torch

from src.block import Backbone
from src.config import Step2Config
from src.scan import scan, scan_chunked, scan_reference
from src.value_side import ema_prefix, ema_reference, rho_bias

F64 = dict(rtol=1e-12, atol=1e-12)
CUDA = torch.cuda.is_available()


def scan_inputs(B=2, L=128, n=16, P=8, family="gdn2", seed=0,
                dtype=torch.float64, rho_lo=0.5):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, dtype=dtype)

    log_alpha = -0.3 * torch.rand(B, L, n, generator=g, dtype=dtype)
    k = rnd(B, L, n)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    if family == "mamba2":
        w = r = None
    elif family == "gdn":
        beta = 2.0 * torch.rand(B, L, 1, generator=g, dtype=dtype)
        w, r = -beta * k, k
    else:
        b = torch.rand(B, L, n, generator=g, dtype=dtype)
        w, r = -k, b * k
    v = 0.1 * rnd(B, L, P)
    q = 0.1 * rnd(B, L, n)
    rho = rho_lo + (1 - rho_lo) * torch.rand(B, L, P, generator=g, dtype=dtype)
    return (log_alpha, w, r, k, v, q), torch.log(rho)


# EMA (A1)

@pytest.mark.parametrize("L", [1, 2, 7, 64, 100, 257])
def test_ema_prefix_matches_sequential(L):
    g = torch.Generator().manual_seed(L)
    u = 6.0 * torch.randn(3, L, 5, generator=g, dtype=torch.float64)
    z = torch.randn(3, L, 5, generator=g, dtype=torch.float64)
    torch.testing.assert_close(ema_prefix(u, z), ema_reference(u, z), **F64)


def test_ema_prefix_extreme_gates():
    """rho within 1e-9 of 0 or 1: a cumulative-product form would under/
    overflow; the doubling scan must not."""
    g = torch.Generator().manual_seed(0)
    u = torch.where(torch.rand(2, 512, 4, generator=g) < 0.5, -20.0, 20.0
                    ).double()
    z = torch.randn(2, 512, 4, generator=g, dtype=torch.float64)
    c = ema_prefix(u, z)
    assert torch.isfinite(c).all()
    torch.testing.assert_close(c, ema_reference(u, z), **F64)


def test_ema_is_a_running_mean():
    """Constant rho, constant z: c_t = (1 - rho^t) z."""
    rho, L = 0.9, 50
    u = torch.full((1, L, 1), math.log(rho / (1 - rho)), dtype=torch.float64)
    z = torch.full((1, L, 1), 2.0, dtype=torch.float64)
    t = torch.arange(1, L + 1, dtype=torch.float64).view(1, L, 1)
    torch.testing.assert_close(ema_prefix(u, z), (1 - rho ** t) * 2.0, **F64)


@pytest.mark.skipif(not CUDA, reason="fused EMA needs CUDA")
@pytest.mark.parametrize("N,L,CH", [(3, 64, 40), (2, 513, 256), (5, 1, 7)])
def test_ema_fused_matches_sequential(N, L, CH):
    from src.value_side import ema_fused
    g = torch.Generator().manual_seed(L)
    u = (3.0 * torch.randn(N, L, CH, generator=g)).cuda()
    z = torch.randn(N, L, CH, generator=g).cuda()
    ref = ema_reference(u.double(), z.double())
    assert (ema_fused(u, z).double() - ref).abs().max() < 1e-5


@pytest.mark.skipif(not CUDA, reason="fused EMA needs CUDA")
def test_ema_fused_gradients_match_sequential():
    from src.value_side import ema_fused
    g = torch.Generator().manual_seed(0)
    u0 = (2.0 * torch.randn(3, 200, 70, generator=g)).cuda()
    z0 = torch.randn(3, 200, 70, generator=g).cuda()
    wgt = torch.randn(3, 200, 70, generator=g).cuda()
    grads = []
    for fn, dt in ((ema_fused, torch.float32), (ema_reference, torch.float64)):
        u = u0.detach().to(dt).clone().requires_grad_()
        z = z0.detach().to(dt).clone().requires_grad_()
        (fn(u, z) * wgt.to(dt)).sum().backward()
        grads.append((u.grad.double(), z.grad.double()))
    for gf, gr in zip(*grads):
        assert ((gf - gr).abs().max() / gr.abs().max()) < 1e-5


def test_rho_bias_timescales():
    b = rho_bias(32, (10.0, 1e4))
    tau = 1.0 / (1.0 - torch.sigmoid(b))
    assert abs(tau[0].item() - 10.0) < 1e-9 and abs(tau[-1].item() - 1e4) < 1e-6
    ratios = tau[1:] / tau[:-1]                   # log-uniform spacing
    torch.testing.assert_close(ratios, ratios[0].expand_as(ratios),
                               rtol=1e-9, atol=0)


# value-side decay (A2)

def dense_value_decay(log_alpha, w, r, k, v, q, log_rho):
    """Oracle straight from the definition, key-by-value layout:
    S_t = G_t S_{t-1} Diag(rho_t) + k_t z_t^T,  y_t = S_t^T q_t."""
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    S = torch.zeros(B, n, P, dtype=v.dtype)
    eye = torch.eye(n, dtype=v.dtype)
    ys = []
    for t in range(L):
        G = torch.diag_embed(torch.exp(log_alpha[:, t]))
        if w is not None:
            G = (eye + w[:, t].unsqueeze(-1) * r[:, t].unsqueeze(-2)) @ G
        S = (G @ S) * torch.exp(log_rho[:, t]).unsqueeze(-2) \
            + k[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2)
        ys.append((S * q[:, t].unsqueeze(-1)).sum(-2))
    return torch.stack(ys, dim=1), S.transpose(-1, -2)


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
def test_reference_matches_definition(family):
    ins, log_rho = scan_inputs(L=48, family=family, seed=1)
    y, _, (S1, _) = scan_reference(*ins, log_rho=log_rho)
    yd, Sd = dense_value_decay(*ins, log_rho)
    torch.testing.assert_close(y, yd, **F64)
    torch.testing.assert_close(S1, Sd, **F64)


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
def test_neutral_rho_is_baseline_scan(family):
    """rho = 1 reproduces the baseline: bit-for-bit on the sequential path,
    and on both chunked routes."""
    ins, _ = scan_inputs(L=128, family=family, seed=2)
    zero = torch.zeros(2, 128, 8, dtype=torch.float64)
    y0, _, (S0, _) = scan_reference(*ins)
    y1, _, (S1, _) = scan_reference(*ins, log_rho=zero)
    assert torch.equal(y0, y1) and torch.equal(S0, S1)
    yc, _, (Sc, _) = scan_chunked(*ins, chunk=32)
    for route in ("exact", "rescale"):
        y2, _, (S2, _) = scan_chunked(*ins, chunk=32, log_rho=zero,
                                      vd_route=route)
        assert torch.equal(yc, y2) and torch.equal(Sc, S2)


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
@pytest.mark.parametrize("route", ["exact", "rescale"])
@pytest.mark.parametrize("L,chunk", [(64, 64), (256, 64), (128, 32), (96, 16)])
def test_sequential_vs_chunked(family, route, L, chunk):
    ins, log_rho = scan_inputs(L=L, family=family, seed=L + chunk)
    yr, _, (Sr, _) = scan_reference(*ins, log_rho=log_rho)
    yc, _, (Sc, _) = scan_chunked(*ins, chunk=chunk, log_rho=log_rho,
                                  vd_route=route)
    torch.testing.assert_close(yc, yr, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(Sc, Sr, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("route", ["exact", "rescale"])
def test_carried_state(route):
    """Scanning two halves with the carried state equals one scan."""
    ins, log_rho = scan_inputs(L=128, seed=5)
    def cut(t, sl):
        return None if t is None else t[:, sl]
    a, b = slice(0, 64), slice(64, 128)
    yf, _, (Sf, _) = scan_reference(*ins, log_rho=log_rho)
    ya, _, st = scan_chunked(*[cut(t, a) for t in ins], chunk=32,
                             log_rho=log_rho[:, a], vd_route=route)
    yb, _, (Sb, _) = scan_chunked(*[cut(t, b) for t in ins], state0=st,
                                  chunk=32, log_rho=log_rho[:, b],
                                  vd_route=route)
    torch.testing.assert_close(torch.cat([ya, yb], 1), yf,
                               rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(Sb, Sf, rtol=1e-10, atol=1e-11)


def test_routes_agree_on_gradients():
    ins, log_rho = scan_inputs(L=64, seed=7)
    grads = {}
    for route in ("exact", "rescale"):
        leaves = [None if t is None else t.clone().requires_grad_() for t in ins]
        lr = log_rho.clone().requires_grad_()
        y, _, _ = scan_chunked(*leaves, chunk=32, log_rho=lr, vd_route=route)
        y.square().sum().backward()
        grads[route] = [t.grad for t in leaves] + [lr.grad]
    for ge, gr in zip(grads["exact"], grads["rescale"]):
        torch.testing.assert_close(gr, ge, rtol=1e-9, atol=1e-11)


def test_value_decay_rejects_degree2():
    ins, log_rho = scan_inputs(L=32)
    qa = qb = ins[-1]
    with pytest.raises(NotImplementedError):
        scan_reference(*ins, qa, qb, log_rho=log_rho)


# whole block, fp64

DIMS = dict(d_model=32, n_heads=2, key_dim=16, head_dim=16, gen_width=16,
            n_blocks=2, family="gdn2", use_degree2=False, vocab=20,
            input_dim=None, out_dim=20, chunk=32, use_checkpoint=False)
ARMS = {"A1": dict(centred_write=True), "A2": dict(value_decay=True),
        "A3": dict(centred_write=True, value_decay=True)}


def build(seed=0, **kw):
    torch.manual_seed(seed)
    return Backbone(Step2Config(**{**DIMS, **kw})).double().eval()


def tokens(B=3, L=96, seed=0):
    return torch.randint(0, 20, (B, L),
                         generator=torch.Generator().manual_seed(seed))


def set_neutral(model):
    """g = 0 is the construction default; rho = 1 needs a saturated bias."""
    for blk in model.blocks:
        if blk.mixer.cfg.value_decay:
            with torch.no_grad():
                blk.mixer.rho_proj.bias.fill_(60.0)   # sigmoid == 1 in fp64


def randomize(model, seed=11):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for blk in model.blocks:
            m = blk.mixer
            m.rho_proj.weight.copy_(0.5 * torch.randn(
                m.rho_proj.weight.shape, generator=g, dtype=torch.float64))
            m.rho_proj.bias.copy_(1.0 + torch.randn(
                m.rho_proj.bias.shape, generator=g, dtype=torch.float64))
            if hasattr(m, "centre_gain"):
                m.centre_gain.copy_(torch.randn(
                    m.centre_gain.shape, generator=g, dtype=torch.float64))


@pytest.mark.parametrize("arm", ["A1", "A2", "A3"])
def test_arm_shares_the_baseline_init(arm):
    """Same seed -> every parameter the arm shares with A0 is identical, so
    the arms start from the same network (the new projection must not
    consume the global RNG)."""
    base, model = build(), build(**ARMS[arm])
    sd, extra = model.state_dict(), set()
    for name, p in base.state_dict().items():
        assert torch.equal(p, sd[name]), name
    extra = set(sd) - set(base.state_dict())
    assert extra and all("rho_proj" in n or "centre_gain" in n for n in extra)


@pytest.mark.parametrize("arm", ["A1", "A2", "A3"])
@pytest.mark.parametrize("impl", ["reference", "chunked"])
def test_arm_equals_baseline_at_neutral(arm, impl):
    x = tokens()
    base = build(scan_impl=impl)
    model = build(scan_impl=impl, **ARMS[arm])
    if arm == "A1":
        # g = 0 must neutralise the arm whatever rho is doing
        randomize(model)
        with torch.no_grad():
            for blk in model.blocks:
                blk.mixer.centre_gain.zero_()
    set_neutral(model)
    with torch.no_grad():
        torch.testing.assert_close(model(x), base(x), **F64)


@pytest.mark.parametrize("arm", ["A1", "A2", "A3"])
def test_arm_departs_from_baseline_when_active(arm):
    x = tokens()
    base, model = build(), build(**ARMS[arm])
    randomize(model)
    with torch.no_grad():
        assert (model(x) - base(x)).abs().max() > 1e-4


@pytest.mark.parametrize("arm", ["A1", "A2", "A3"])
@pytest.mark.parametrize("chunk", [32, 16])
def test_arm_sequential_vs_chunked(arm, chunk):
    """scan_impl='reference' is sequential end to end (sequential EMA and
    sequential scan); 'chunked' uses the prefix EMA and the 3-phase scan."""
    x = tokens(L=96, seed=3)
    seq = build(scan_impl="reference", **ARMS[arm])
    chk = build(scan_impl="chunked", chunk=chunk, **ARMS[arm])
    randomize(seq)
    chk.load_state_dict(seq.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(chk(x), seq(x), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("arm", ["A1", "A2", "A3"])
def test_arm_is_causal(arm):
    model = build(**ARMS[arm])
    randomize(model)
    x = tokens(L=64, seed=4)
    x2 = x.clone()
    x2[:, 40:] = (x2[:, 40:] + 7) % 20
    with torch.no_grad():
        ya, yb = model(x), model(x2)
    torch.testing.assert_close(ya[:, :40], yb[:, :40], **F64)
    assert (ya[:, 40:] - yb[:, 40:]).abs().max() > 1e-6


def test_config_guards():
    with pytest.raises(ValueError):
        Step2Config(value_decay=True)                       # degree-2 default
    with pytest.raises(ValueError):
        Step2Config(value_decay=True, use_degree2=False, scan_impl="matmul")
    with pytest.raises(ValueError):
        Step2Config(family="attention", use_degree2=False, centred_write=True)


def test_gradients_reach_new_parameters():
    model = build(**ARMS["A3"]).train()
    x = tokens(L=64)
    model(x).square().mean().backward()
    for blk in model.blocks:
        m = blk.mixer
        assert m.rho_proj.weight.grad.abs().max() > 0
        assert m.rho_proj.bias.grad.abs().max() > 0
        assert m.centre_gain.grad.abs().max() > 0


# fused kernel route, fp32

def _cuda(ins):
    return [None if t is None else t.cuda() for t in ins]


@pytest.mark.skipif(not CUDA, reason="fused kernels need CUDA")
@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
@pytest.mark.parametrize("L,chunk", [(128, 64), (256, 64), (128, 32)])
def test_fused_kernel_matches_reference(family, L, chunk):
    ins, log_rho = scan_inputs(B=3, L=L, P=32, seed=L, dtype=torch.float32,
                               family=family, rho_lo=0.3)
    cins, clr = _cuda(ins), log_rho.cuda()
    yf, _, (Sf, _) = scan(*cins, impl="fused", chunk=chunk, log_rho=clr)
    yr, _, (Sr, _) = scan_reference(*cins, log_rho=clr)
    assert (yf - yr).abs().max() < 1e-4
    assert (Sf - Sr).abs().max() < 1e-4


@pytest.mark.skipif(not CUDA, reason="fused kernels need CUDA")
def test_fused_kernel_neutral_rho_is_bitwise_baseline():
    ins, _ = scan_inputs(B=3, L=128, P=32, seed=4, dtype=torch.float32)
    cins = _cuda(ins)
    zero = torch.zeros(3, 128, 32, device="cuda")
    y0, _, (S0, _) = scan(*cins, impl="fused", chunk=64)
    y1, _, (S1, _) = scan(*cins, impl="fused", chunk=64, log_rho=zero)
    assert torch.equal(y0, y1) and torch.equal(S0, S1)


@pytest.mark.skipif(not CUDA, reason="fused kernels need CUDA")
@pytest.mark.parametrize("family", ["mamba2", "gdn2"])
@pytest.mark.parametrize("B,L", [(2, 128), (96, 512)])
def test_fused_kernel_gradients_match_eager(family, B, L):
    """(96, 512) is past the 1.5 GB replay-scratch limit, so the backward
    runs batch-tiled -- the path every LM-scale training step takes."""
    if B * L * 32 * 256 * 4 > 1.5e9:
        assert -(-B * L * 32 * 256 * 4 // int(1.5e9)) > 1
    ins, log_rho = scan_inputs(B=B, L=L, P=32, seed=9, dtype=torch.float32,
                               family=family, rho_lo=0.3)
    grads = {}
    for impl in ("fused", "chunked"):
        leaves = [None if t is None else t.cuda().requires_grad_() for t in ins]
        lr = log_rho.cuda().requires_grad_()
        y, _, (S, _) = scan(*leaves, impl=impl, chunk=64, log_rho=lr)
        (y.square().sum() + S.square().sum()).backward()
        grads[impl] = [t.grad for t in leaves if t is not None] + [lr.grad]
    for gf, ge in zip(grads["fused"], grads["chunked"]):
        scale = ge.abs().max().clamp_min(1e-6)
        assert ((gf - ge).abs().max() / scale) < 1e-4


@pytest.mark.skipif(not CUDA, reason="fused kernels need CUDA")
def test_fused_kernel_survives_hard_resets():
    """rho ~ e^-40 inside a chunk: exact for the kernel route, refused by
    the rescale route (it would need 1/rho products past fp32 range)."""
    ins, log_rho = scan_inputs(B=2, L=128, P=32, seed=10, dtype=torch.float32)
    log_rho = log_rho.clone()
    log_rho[:, 20] = -40.0
    log_rho[:, 90, :8] = -200.0
    cins, clr = _cuda(ins), log_rho.cuda()
    y, _, _ = scan(*cins, impl="fused", chunk=64, log_rho=clr)
    yr, _, _ = scan_reference(*cins, log_rho=clr)
    assert torch.isfinite(y).all() and (y - yr).abs().max() < 1e-4
    with pytest.raises(FloatingPointError):
        scan(*cins, impl="fused", chunk=64, log_rho=clr, vd_route="rescale")


@pytest.mark.skipif(not CUDA, reason="fused kernels need CUDA")
def test_fused_rescale_route_agrees_in_range():
    """The kernel-free route (unmodified kernel fed z / g) as an independent
    check on the HAS_RHO kernel."""
    ins, log_rho = scan_inputs(B=3, L=256, P=32, seed=12, dtype=torch.float32,
                               rho_lo=0.7)
    cins, clr = _cuda(ins), log_rho.cuda()
    ya, _, (Sa, _) = scan(*cins, impl="fused", chunk=64, log_rho=clr)
    yb, _, (Sb, _) = scan(*cins, impl="fused", chunk=64, log_rho=clr,
                          vd_route="rescale")
    assert (ya - yb).abs().max() < 1e-4 and (Sa - Sb).abs().max() < 1e-4


@pytest.mark.skipif(not CUDA, reason="fused kernels need CUDA")
@pytest.mark.parametrize("arm", ["A1", "A2", "A3"])
def test_fused_block_matches_sequential_block(arm):
    """Whole fp32 model on the training path (fused kernel) vs the fully
    sequential path."""
    torch.manual_seed(0)
    kw = {**DIMS, "d_model": 64, "n_heads": 2, "head_dim": 32, "chunk": 64,
          **ARMS[arm]}
    seq = Backbone(Step2Config(scan_impl="reference", **kw)).cuda().eval()
    fus = Backbone(Step2Config(scan_impl="fused", **kw)).cuda().eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for blk in seq.blocks:
            m = blk.mixer
            m.rho_proj.weight.copy_(0.05 * torch.randn(
                m.rho_proj.weight.shape, generator=g))
            if hasattr(m, "centre_gain"):
                m.centre_gain.copy_(torch.randn(m.centre_gain.shape,
                                                generator=g))
    fus.load_state_dict(seq.state_dict())
    x = tokens(B=4, L=256, seed=2).cuda()
    with torch.no_grad():
        assert (fus(x) - seq(x)).abs().max() < 1e-3


# Test 1 arm definitions

def _lm_cfg(overrides, scan_impl="fused"):
    from src.train_lm import LM_DIMS
    kw = dict(LM_DIMS, family="gdn2", use_degree2=False, vocab=256,
              input_dim=None, out_dim=256, scan_impl=scan_impl,
              gate2_init=0.02, split_norms=False)
    kw.update(overrides or {})
    return Step2Config(**kw)


def _run_lm_arms():
    from scripts.run_lm import ARMS as lm_arms

    return {arm[0]: arm for arm in lm_arms}


def test_test1_a0_is_the_existing_gdn2_arm():
    arms = _run_lm_arms()
    assert arms["t1-a0"][1:3] == arms["d1-gdn2"][1:3]
    assert _lm_cfg(arms["t1-a0"][3]) == _lm_cfg(arms["d1-gdn2"][3])
    assert _lm_cfg(arms["t1-a0-cloud"][3]) == _lm_cfg(arms["d1-gdn2-cloud"][3])


@pytest.mark.parametrize("scale,floor", [("", 2_644_000), ("-x10", 26_440_000)])
def test_test1_parameter_counts_match_within_one_percent(scale, floor):
    arms = _run_lm_arms()

    def count(name):
        return sum(
            p.numel() for p in Backbone(_lm_cfg(arms[name][3])).parameters())

    base = count(f"t1-a0{scale}")
    assert base >= floor
    for tag in ("a1", "a2", "a3"):
        assert abs(count(f"t1-{tag}{scale}") - base) / base < 0.01


def test_state_floats_per_layer():
    from src.train_lm import state_floats_per_layer
    assert state_floats_per_layer(_lm_cfg(None)) == 8 * 32 * 16
    cfg2 = _lm_cfg({"use_degree2": True, "split_norms": True})
    assert state_floats_per_layer(cfg2) == 8 * 32 * (16 + 120)


def test_enwik8_full_split_windows(monkeypatch):
    """Whole-split bpb visits every non-overlapping window once and equals
    the token-weighted mean of the per-window losses."""
    import math as m

    import src.lm_tasks as lt
    data = torch.randint(0, 256, (1000,), dtype=torch.uint8,
                         generator=torch.Generator().manual_seed(0))
    monkeypatch.setattr(lt, "_ENWIK8", {"val": data})

    class Uniform(torch.nn.Module):
        seen = 0

        def forward(self, x):
            Uniform.seen += x.numel()
            return torch.zeros(*x.shape, 256)

    bpb = lt.enwik8_full_split_bpb(Uniform(), "val", 64, "cpu",
                                   tokens_per_batch=200)
    assert Uniform.seen == (999 // 64) * 64
    assert abs(bpb - m.log2(256)) < 1e-6
