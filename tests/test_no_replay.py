"""Reference, streaming, gradient and mixer coverage for the no-replay scan."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from src import cell_runner
from src import scan as scans
from src.block import Step2Mixer
from src.config import Step2Config
from src.fused import HAS_TRITON
from src.scan import scan, scan_no_replay, scan_reference
from tests.test_scan import make_inputs

cuda = pytest.mark.skipif(not HAS_TRITON, reason="requires CUDA and Triton")


@pytest.mark.parametrize("fallback,phase", [("chunked", "eager"), ("fused", "fused")])
def test_auto_cpu_preserves_tiled_backend_and_options(fallback, phase):
    assert Step2Config().scan_impl == "auto"
    args = make_inputs(L=16, P=32)
    with patch.object(scans, "scan_chunked", wraps=scans.scan_chunked) as tiled:
        actual = scan(*args, chunk=8, fallback=fallback, use_checkpoint=True)
    assert tiled.call_count == 1
    assert tiled.call_args.kwargs["phase_a"] == phase
    assert tiled.call_args.kwargs["use_checkpoint"]
    torch.testing.assert_close(actual, scan_reference(*args), atol=1e-5, rtol=1e-5)


def test_auto_cpu_partial_chunk_and_explicit_backends():
    args = make_inputs(L=19, P=32)
    torch.testing.assert_close(scan(*args), scan_reference(*args))
    with pytest.raises(ValueError, match="divisible"):
        scan(*args, impl="chunked")
    with pytest.raises(ValueError, match="scan_fallback"):
        Step2Config(scan_fallback="invalid")
    with patch.object(scans, "no_replay_supported", side_effect=AssertionError):
        for impl in ("reference", "chunked", "fused", "matmul"):
            scan(*args, impl=impl, chunk=19)


def test_auto_keeps_value_decay_for_degree_one():
    args = make_inputs(L=16, P=32, degree2=False)
    log_rho = torch.full_like(args[4], -0.2)
    actual = scan(*args, chunk=8, log_rho=log_rho)
    expected = scan_reference(*args, log_rho=log_rho)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    with pytest.raises(NotImplementedError, match="degree-1"):
        scan(*make_inputs(L=16, P=32), log_rho=log_rho)


@pytest.mark.parametrize("mode", ["sym2k", "overwrite", "overwrite_frame"])
def test_auto_other_readouts_retain_backend(mode):
    cfg = Step2Config(d_model=16, n_heads=1, head_dim=4, key_dim=4, chunk=4,
                      deg2_mode=mode, short_conv=0, gate2_init=.1)
    mixer = Step2Mixer(cfg)
    for length, expected in [(8, "chunked"), (7, "reference")]:
        x = torch.randn(2, length, 16)
        cfg.scan_impl = "auto"
        actual = mixer(x)
        cfg.scan_impl = expected
        torch.testing.assert_close(actual, mixer(x))


def test_fallback_and_validation():
    args = make_inputs(L=17, n=4, P=3)
    actual = scan(*args, impl="no_replay", chunk=5)
    torch.testing.assert_close(actual, scan_reference(*args))
    assert scan_no_replay(*args, return_state=False)[2] is None
    with pytest.raises(ValueError, match="positive"):
        scan(*args, impl="no_replay", chunk=0)
    with pytest.raises(ValueError, match="state shapes"):
        scan(*args, impl="no_replay", state0=(args[0], args[0]))
    with pytest.raises(ValueError, match="area queries"):
        scan(*args[:6], impl="no_replay")
    with pytest.raises(ValueError, match="lambda2k"):
        Step2Config(scan_impl="no_replay", use_degree2=False)
    with pytest.raises(ValueError, match="lambda2k"):
        Step2Config(scan_impl="no_replay", deg2_mode="sym2k")


@pytest.mark.parametrize("degree,impl", [("1", "no_replay"), ("0", "fused")])
def test_cell_backend(monkeypatch, degree, impl):
    monkeypatch.setattr("sys.argv", ["cell_runner", "--arm", "example", "--family", "gdn2",
                                    "--degree2", degree, "--seed", "0", "--lr", ".001",
                                    "--steps", "1", "--out", ".", "--device", "cpu",
                                    "--scan-impl", "no_replay"])
    settings = {}
    monkeypatch.setattr(cell_runner, "run_cell", lambda *args, **kw: settings.update(kw))
    cell_runner.main()
    assert settings["cfg_overrides"]["scan_impl"] == impl


def _inputs(length):
    return [t.cuda().requires_grad_() for t in make_inputs(L=length, P=32, seed=length)]


@cuda
@pytest.mark.parametrize("family", ["gdn", "gdn2"])
def test_auto_cuda_direct_and_mixer(family):
    from src import no_replay

    args = [x.cuda() for x in make_inputs(L=67, P=32, family=family)]
    cfg = Step2Config(family=family, gate2_init=.1)
    mixer = Step2Mixer(cfg)
    x = torch.randn(2, 38, cfg.d_model)
    with patch.object(no_replay, "scan_no_replay", wraps=no_replay.scan_no_replay) as fast:
        actual = scan(*args)
        torch.testing.assert_close(actual, scan_reference(*args), atol=2e-5, rtol=2e-5)
        assert fast.call_count == 1 and fast.call_args.args[-1] is True
        mixer(x)
        assert fast.call_count == 1
        with torch.autocast("cuda"):
            mixer.cuda()(x.cuda()).float().sum().backward()
        assert fast.call_count == 2 and fast.call_args.args[-1] is False
        assert mixer.gate2.grad.isfinite().all()
        mixer.cpu()(x)
        assert fast.call_count == 2


@cuda
@pytest.mark.parametrize("kw", [
    {"degree2": False}, {"family": "mamba2"}, {"n": 8}, {"P": 16},
    {"dtype": torch.float64}, {},
])
def test_auto_cuda_fallback(kw, monkeypatch):
    if not kw:
        monkeypatch.setattr("src.fused.HAS_TRITON", False)
    args = [None if x is None else x.cuda()
            for x in make_inputs(**{"L": 16, "P": 32, **kw})]
    with patch.object(scans, "scan_chunked", wraps=scans.scan_chunked) as tiled:
        actual = scan(*args, chunk=8)
    assert tiled.call_count == 1
    torch.testing.assert_close(actual, scan_reference(*args), atol=2e-5, rtol=2e-5)


@cuda
def test_auto_propagates_kernel_errors(monkeypatch):
    def fail(*args):
        raise RuntimeError("kernel failed")

    monkeypatch.setattr("src.no_replay.scan_no_replay", fail)
    with pytest.raises(RuntimeError, match="kernel failed"):
        scan(*_inputs(64))


@cuda
def test_terminal_only_loss(monkeypatch):
    args = _inputs(73)
    _, _, expected = scan_reference(*args)
    monkeypatch.setattr("src.scan.scan_reference", lambda *a, **kw: pytest.fail("fallback"))
    _, _, end = scan(*args, impl="no_replay")
    weights = tuple(torch.randn_like(t) for t in end)
    actual = torch.autograd.grad(end, args[:5], weights)
    target = torch.autograd.grad(expected, args[:5], weights)
    torch.testing.assert_close(actual, target, atol=1e-4, rtol=1e-4)


@cuda
@pytest.mark.parametrize("length,chunk,initial", [
    (1, 32, False), (17, 32, True), (32, 32, False), (33, 32, True),
    (38, 64, False), (65, 8, False), (128, 64, True), (131, 32, False),
])
def test_outputs_states_and_gradients(length, chunk, initial):
    torch.manual_seed(length)
    args = _inputs(length)
    if length == 65:
        args[0] = torch.zeros_like(args[0], requires_grad=True)  # no decay
    inputs = args.copy()
    state = None
    if initial:
        s = torch.randn(2, 32, 16, device="cuda", requires_grad=True)
        raw = torch.randn(2, 32, 16, 16, device="cuda", requires_grad=True)
        inputs.extend([s, raw])
        # Differentiate on the antisymmetric subspace, as required by apply_lambda2.
        state = (s, raw - raw.transpose(-1, -2))
    y, area, (st, ot) = scan(*args, state0=state, impl="no_replay", chunk=chunk)
    assert torch.equal(ot, -ot.transpose(-1, -2))
    state64 = (s.double(), raw.double() - raw.double().transpose(-1, -2)) if initial else None
    y0, a0, (st0, ot0) = scan_reference(*(x.double() for x in args), state0=state64)
    outs = (y, area, st, ot)
    refs = (y0, a0, st0, ot0)
    weights = tuple(torch.randn_like(x) for x in outs)
    grads = torch.autograd.grad(outs, inputs, weights)
    expected = torch.autograd.grad(refs, inputs, weights)
    torch.testing.assert_close(outs, tuple(x.float() for x in refs), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(grads, expected, atol=1e-4, rtol=1e-4)
    with torch.no_grad():
        actual = scan(*args, state0=state, impl="no_replay", chunk=chunk)
        torch.testing.assert_close(actual, (y, area, (st, ot)))


@cuda
def test_streaming_gradient_reaches_first_write():
    args = _inputs(77)
    with torch.no_grad():
        args[0].zero_()
    _, _, carry = scan(*(x[:, :35] for x in args), impl="no_replay")
    _, area, state = scan(*(x[:, 35:] for x in args), state0=carry, impl="no_replay")
    _, expected, end = scan_reference(*args)
    torch.testing.assert_close((area, state), (expected[:, 35:], end), atol=2e-5, rtol=2e-5)
    grad = torch.autograd.grad(area[:, -1].sum(), args, allow_unused=True)
    ref = torch.autograd.grad(expected[:, -1].sum(), args, allow_unused=True)
    assert grad[4][:, 0].norm() > 0
    for x, g, target in zip(args, grad, ref):
        torch.testing.assert_close(g, target if target is not None else torch.zeros_like(x),
                                   atol=1e-4, rtol=1e-4)


@cuda
@pytest.mark.parametrize("length,amp", [(38, False), (38, True), (97, False), (97, True)])
def test_mixer(length, amp):
    torch.manual_seed(12)
    cfg = Step2Config(scan_impl="no_replay", gate2_init=0.1, split_norms=True)
    mixer = Step2Mixer(cfg).cuda()
    ref = Step2Mixer(replace(cfg, scan_impl="reference")).cuda()
    ref.load_state_dict(mixer.state_dict())
    x = torch.randn(3, length, cfg.d_model, device="cuda", requires_grad=True)
    weight = torch.randn_like(x)

    def run(model):
        with torch.autocast("cuda", enabled=amp):
            y = model(x)
        grads = torch.autograd.grad(y, (x, *model.parameters()), weight)
        return y, torch.cat([g.flatten() for g in grads])

    y, grad = run(mixer)
    expected, target = run(ref)
    tol = 0.005 if amp else 2e-5
    torch.testing.assert_close(y, expected, atol=tol, rtol=tol)
    assert (grad - target).norm() < tol * target.norm()
    with torch.no_grad(), torch.autocast("cuda", enabled=amp):
        torch.testing.assert_close(mixer(x), y, atol=tol, rtol=tol)
