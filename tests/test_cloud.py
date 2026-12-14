"""Cloud execution profile: scan_cloud drivers, SNAP=1 kernels, config
wiring, TF32/compile switches. The local suites pin default SNAP=8; here
the cloud knobs are set explicitly per test (monkeypatch restores env)."""
import os

import pytest
import torch

from src.cloud import call_maybe_compiled, cloud_env
from src.config import Step2Config
from src.scan_cloud import scan_ow_cloud, scan_ow_frame_cloud
from src.scan_ow import scan_ow_chunked
from src.scan_ow_frame import scan_ow_frame_chunked
from tests.test_ow import _rand_inputs

CUDA = torch.cuda.is_available()
AMPERE = CUDA and torch.cuda.get_device_capability(0) >= (8, 0)


def _cloud_knobs(monkeypatch, tf32="0", compile_="0"):
    monkeypatch.setenv("STEP2_OW_SNAP", "1")
    monkeypatch.setenv("STEP2_OW_PB", "4")
    monkeypatch.setenv("STEP2_OW_WARPS", "8")
    monkeypatch.setenv("STEP2_CLOUD_TF32", tf32)
    monkeypatch.setenv("STEP2_CLOUD_COMPILE", compile_)


def test_config_accepts_cloud_for_overwrite_family():
    Step2Config(deg2_mode="overwrite", scan_impl="cloud",
                overwrite_weight="beta_r")
    Step2Config(deg2_mode="overwrite_frame", scan_impl="cloud",
                overwrite_weight="beta_r")
    with pytest.raises(ValueError):
        Step2Config(deg2_mode="sym2k", scan_impl="cloud")
    # degree-1 arms route through the cloud profile too (compile_model)
    Step2Config(scan_impl="cloud", use_degree2=False, family="gdn2")
    Step2Config(scan_impl="cloud", use_degree2=False, family="gdn2",
                alloc_mode="pairwise", alloc_weight=1e-2)
    with pytest.raises(ValueError):
        Step2Config(deg2_mode="lambda2k", scan_impl="cloud", use_degree2=True)


def test_cloud_env_defaults_and_explicit_win(monkeypatch):
    for key in ("STEP2_OW_SNAP", "STEP2_OW_PB", "STEP2_OW_WARPS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("STEP2_CLOUD_TF32", raising=False)
    monkeypatch.setenv("STEP2_OW_PB", "2")   # explicit wins
    cloud_env()
    try:
        from src.cloud import _default_snap
        # SNAP adapts to the card: 1 on >=60 GB, 8 below (and off-CUDA)
        assert os.environ["STEP2_OW_SNAP"] == _default_snap()
        assert os.environ["STEP2_OW_SNAP"] in ("1", "8")
        assert os.environ["STEP2_OW_PB"] == "2"
        assert os.environ["STEP2_OW_WARPS"] == "4"
    finally:
        # cloud_env wrote these directly; monkeypatch never saw them.
        # (monkeypatch.delenv here would RECORD the leaked value and
        # restore it at teardown — pop outside monkeypatch instead.)
        os.environ.pop("STEP2_OW_SNAP", None)
        os.environ.pop("STEP2_OW_WARPS", None)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_tf32_switch_is_opt_in(monkeypatch):
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        _cloud_knobs(monkeypatch)   # pin all knobs so cloud_env leaks nothing
        monkeypatch.delenv("STEP2_CLOUD_TF32", raising=False)
        cloud_env()
        assert torch.backends.cuda.matmul.allow_tf32 is False
        monkeypatch.setenv("STEP2_CLOUD_TF32", "1")
        cloud_env()
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def test_call_maybe_compiled_off_is_identity(monkeypatch):
    monkeypatch.delenv("STEP2_CLOUD_COMPILE", raising=False)

    def f(x):
        return x * 2 + 1

    x = torch.arange(4.0)
    assert torch.equal(call_maybe_compiled(f, x), f(x))


def test_cpu_fallback_matches_chunked(monkeypatch):
    _cloud_knobs(monkeypatch)
    ins = _rand_inputs(2, 32, 8, 4, "gdn2", dtype=torch.float32, seed=3)
    y1c, y2c, _ = scan_ow_cloud(*ins, chunk=16, weight="ones")
    y1e, y2e, _ = scan_ow_chunked(*ins, chunk=16, weight="ones")
    assert torch.allclose(y1c, y1e, atol=1e-5)
    assert torch.allclose(y2c, y2e, atol=1e-5)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("driver,ref", [
    (scan_ow_cloud, scan_ow_chunked),
    (scan_ow_frame_cloud, scan_ow_frame_chunked),
])
def test_cloud_matches_eager_with_grads(monkeypatch, driver, ref):
    """SNAP=1 + pb=4 cloud profile vs the eager reference, fwd and bwd."""
    _cloud_knobs(monkeypatch)
    monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", "0")
    ins = _rand_inputs(2, 64, 16, 8, "gdn2", dtype=torch.float32, seed=11)
    gsets, outs = [], []
    for fn, kw in ((driver, {}), (ref, {})):
        leaves = tuple(x.clone().detach().cuda().requires_grad_(True)
                       for x in ins)
        y1, y2, (S1, Xi) = fn(*leaves, chunk=16, weight="beta_r", **kw)
        outs.append((y1, y2))
        (y1.pow(2).sum() + y2.pow(2).sum()
         + S1.pow(2).sum() + Xi.pow(2).sum()).backward()
        gsets.append([x.grad for x in leaves])
    (y1c, y2c), (y1e, y2e) = outs
    assert torch.allclose(y1c, y1e, atol=1e-4)
    assert torch.allclose(y2c, y2e, atol=1e-4)
    rels = [(a - b).abs().max() / (a.abs().max() + b.abs().max() + 1e-8)
            for a, b in zip(*gsets)]
    assert max(rels) < 1e-4, max(rels)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_snap1_matches_snap8_grads(monkeypatch):
    """The SNAP-restructured kernels: per-token vs grouped storage agree
    to fp32 rounding (measured ~1e-7 rel; the two chains reduce in
    different layouts, so bitwise equality is not expected)."""
    monkeypatch.setenv("STEP2_OW_ATOMIC_GRADS", "0")
    monkeypatch.setenv("STEP2_OW_PB", "2")
    grads = []
    for snap in ("1", "8"):
        monkeypatch.setenv("STEP2_OW_SNAP", snap)
        leaves = tuple(x.clone().detach().cuda().requires_grad_(True)
                       for x in _rand_inputs(2, 64, 16, 8, "gdn2",
                                             dtype=torch.float32, seed=5))
        y1, y2, _ = scan_ow_chunked(*leaves, chunk=16, weight="ones",
                                    phase_a="fused")
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        grads.append([x.grad for x in leaves])
    for g0, g1 in zip(*grads):
        rel = (g0 - g1).abs().max() / (g0.abs().max() + 1e-8)
        assert rel < 1e-6, rel


@pytest.mark.skipif(not AMPERE, reason="TF32 needs Ampere+ tensor cores")
def test_tf32_tolerance(monkeypatch):
    """Cloud gate: TF32 outputs must stay within 2e-3 relative of fp32.
    Runs only on the target (cloud) card."""
    _cloud_knobs(monkeypatch, tf32="0")
    ins = _rand_inputs(2, 64, 16, 8, "gdn2", dtype=torch.float32, seed=7)
    leaves = tuple(x.cuda() for x in ins)
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        y1a, y2a, _ = scan_ow_cloud(*leaves, chunk=16, weight="beta_r")
        monkeypatch.setenv("STEP2_CLOUD_TF32", "1")
        y1b, y2b, _ = scan_ow_cloud(*leaves, chunk=16, weight="beta_r")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    for a, b in ((y1a, y1b), (y2a, y2b)):
        rel = (a - b).abs().max() / a.abs().max().clamp_min(1e-8)
        assert rel < 2e-3, rel


# ---------------------------------------------------------------- degree-1


def _d1_cfg(**kw):
    from src.train_lm import LM_DIMS
    base = dict(LM_DIMS, family="gdn2", use_degree2=False, vocab=64,
                input_dim=None, out_dim=64, split_norms=False,
                alloc_mode="pairwise", alloc_weight=1e-2, alloc_chunk=64)
    base.update(kw)
    return Step2Config(**base)


def _d1_pair(monkeypatch, device, **kw):
    """Same-weights (fused, cloud) Backbones."""
    from src.block import Backbone
    _cloud_knobs(monkeypatch)
    torch.manual_seed(0)
    ref = Backbone(_d1_cfg(scan_impl="fused", **kw)).to(device)
    cloud = Backbone(_d1_cfg(scan_impl="cloud", **kw)).to(device)
    cloud.load_state_dict(ref.state_dict())
    return ref, cloud


def _loss_and_grads(model, fwd, x):
    pred = fwd(x)
    loss = pred.float().logsumexp(-1).mean() + model.auxiliary_loss()
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    return loss.detach(), model.auxiliary_loss().detach(), grads


def _assert_close_grads(ga, gb, tol):
    for name in ga:
        a, b = ga[name], gb[name]
        assert (a is None) == (b is None), name
        if a is not None:
            scale = a.abs().max().item() + 1e-6
            assert (a - b).abs().max().item() / scale < tol, name


def test_compile_model_off_is_identity(monkeypatch):
    from src.cloud import compile_model
    _cloud_knobs(monkeypatch, compile_="0")
    m = torch.nn.Linear(2, 2)
    assert compile_model(m) is m


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused needs CUDA")
def test_d1_cloud_matches_fused(monkeypatch):
    """scan_impl='cloud' on a degree-1 model = fused kernels, no
    rematerialization; identical forward/backward to impl='fused'."""
    ref, cloud = _d1_pair(monkeypatch, "cuda")
    x = torch.randint(0, 64, (4, 128), device="cuda")
    la, aa, ga = _loss_and_grads(ref, ref, x)
    lb, ab, gb = _loss_and_grads(cloud, cloud, x)
    assert torch.allclose(la, lb, atol=1e-5, rtol=1e-5)
    assert torch.allclose(aa, ab, atol=1e-6, rtol=1e-5)
    _assert_close_grads(ga, gb, 1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused needs CUDA")
def test_d1_compiled_model_matches_eager(monkeypatch):
    """Whole-model torch.compile around the Triton graph break: loss, aux
    loss and every parameter gradient agree with eager in train mode; the
    eval-mode forward agrees too (recompiles for training=False)."""
    from src.cloud import compile_model
    ref, cloud = _d1_pair(monkeypatch, "cuda")
    monkeypatch.setenv("STEP2_CLOUD_COMPILE", "1")
    fwd = compile_model(cloud)
    assert fwd is not cloud
    x = torch.randint(0, 64, (4, 128), device="cuda")
    la, aa, ga = _loss_and_grads(ref, ref, x)
    lb, ab, gb = _loss_and_grads(cloud, fwd, x)
    assert torch.allclose(la, lb, atol=1e-4, rtol=1e-4)
    assert torch.allclose(aa, ab, atol=1e-5, rtol=1e-4)
    assert ab.item() > 0            # dynamo replayed the _alloc_loss side effect
    _assert_close_grads(ga, gb, 1e-4)
    ref.eval()
    fwd.eval()
    assert not cloud.training       # OptimizedModule propagates .eval()
    with torch.no_grad():
        pa, pb = ref(x), fwd(x)
    assert (pa - pb).abs().max().item() < 1e-4 * (pa.abs().max().item() + 1)


def test_launcher_slots_are_gpu_major():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "run_ladder_cloud",
        Path(__file__).resolve().parents[1] / "scripts" / "run_ladder_cloud.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.make_slots(1, 1) == [(0, 0)]
    # spreads across cards before doubling up on one
    assert mod.make_slots(2, 3) == [(0, 0), (1, 0), (0, 1), (1, 1),
                                    (0, 2), (1, 2)]
    assert len(mod.make_slots(8, 4)) == 32
    with pytest.raises(ValueError):
        mod.make_slots(0, 1)
    with pytest.raises(ValueError):
        mod.make_slots(1, 0)


def test_compile_mode_env_validated(monkeypatch):
    from src.cloud import compile_mode
    monkeypatch.delenv("STEP2_CLOUD_COMPILE_MODE", raising=False)
    assert compile_mode() == "default"
    monkeypatch.setenv("STEP2_CLOUD_COMPILE_MODE", "reduce-overhead")
    assert compile_mode() == "reduce-overhead"
    monkeypatch.setenv("STEP2_CLOUD_COMPILE_MODE", "fastest-please")
    with pytest.raises(ValueError):
        compile_mode()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused needs CUDA")
def test_fused_tiles_env_is_exact(monkeypatch):
    """Tile/warp choices are a pure scheduling knob: results identical."""
    from src.fused import fused_tiles
    ref, _ = _d1_pair(monkeypatch, "cuda")
    x = torch.randint(0, 64, (4, 128), device="cuda")
    monkeypatch.delenv("STEP2_FUSED_PB", raising=False)
    monkeypatch.delenv("STEP2_FUSED_WARPS", raising=False)
    assert fused_tiles(True) == (8, 4)
    assert fused_tiles(False) == (32, 2)
    la, aa, ga = _loss_and_grads(ref, ref, x)
    monkeypatch.setenv("STEP2_FUSED_PB", "16")
    monkeypatch.setenv("STEP2_FUSED_WARPS", "8")
    assert fused_tiles(False) == (16, 8)
    lb, ab, gb = _loss_and_grads(ref, ref, x)
    assert torch.allclose(la, lb, atol=1e-5, rtol=1e-5)
    _assert_close_grads(ga, gb, 1e-4)
