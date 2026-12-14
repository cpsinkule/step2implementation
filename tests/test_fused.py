"""Fused Triton Phase A vs eager: outputs, states, and gradients."""
import pytest
import torch

from src.scan import scan, scan_chunked
from tests.test_scan import make_inputs, maxdiff

triton = pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("fused kernel needs CUDA", allow_module_level=True)


def cuda_inputs(**kw):
    return [None if t is None else t.cuda() for t in make_inputs(**kw)]


@pytest.mark.parametrize("L,chunk", [(64, 64), (128, 64), (256, 64), (128, 32)])
def test_fused_matches_eager(L, chunk):
    inputs = cuda_inputs(L=L, n=16, P=32, family="gdn2", seed=21)
    y1e, y2e, (S1e, Ome) = scan_chunked(*inputs, chunk=chunk)
    y1f, y2f, (S1f, Omf) = scan_chunked(*inputs, chunk=chunk, phase_a="fused")
    assert maxdiff(y1e, y1f) < 1e-4
    assert maxdiff(y2e, y2f) < 1e-4
    assert maxdiff(S1e, S1f) < 1e-4
    assert maxdiff(Ome, Omf) < 1e-4


def test_fused_matches_reference_with_state():
    g = torch.Generator().manual_seed(7)
    B, n, P = 2, 16, 32
    S1_0 = torch.randn(B, P, n, generator=g).cuda()
    A = torch.randn(B, P, n, n, generator=g)
    Om_0 = (A - A.transpose(-1, -2)).cuda()
    inputs = cuda_inputs(B=B, L=128, n=n, P=P, family="gdn", seed=22)
    y1r, y2r, (S1r, Omr) = scan(*inputs, state0=(S1_0, Om_0), impl="reference")
    y1f, y2f, (S1f, Omf) = scan(*inputs, state0=(S1_0, Om_0), impl="fused")
    assert maxdiff(y1r, y1f) < 1e-4
    assert maxdiff(y2r, y2f) < 1e-4
    assert maxdiff(Omr, Omf) < 1e-4


def test_fused_grads_match_eager():
    base = cuda_inputs(L=128, n=16, P=32, family="gdn2", seed=23)

    def run(phase_a):
        inputs = [t.clone().requires_grad_(True) for t in base]
        y1, y2, _ = scan_chunked(*inputs, chunk=64, phase_a=phase_a)
        (y1.square().sum() + y2.square().sum()).backward()
        return [t.grad for t in inputs]

    for ge, gf in zip(run("eager"), run("fused")):
        assert maxdiff(ge, gf) < 1e-4


@pytest.mark.parametrize("L,chunk,P", [(128, 64, 32), (64, 32, 8), (128, 64, 8)])
def test_fused_backward_matches_recompute(L, chunk, P):
    """Triton adjoint vs the eager-recompute backward, same fused forward."""
    import src.fused as fused
    base = cuda_inputs(L=L, n=16, P=P, family="gdn2", seed=31)

    def run():
        inputs = [t.clone().requires_grad_(True) for t in base]
        y1, y2, (S1, Om) = scan_chunked(*inputs, chunk=chunk, phase_a="fused")
        (y1.square().sum() + 2 * y2.square().sum()
         + S1.square().sum() + Om.square().sum()).backward()
        return [t.grad for t in inputs]

    fused.FUSED_BACKWARD = True
    gt = run()
    fused.FUSED_BACKWARD = False
    try:
        ge = run()
    finally:
        fused.FUSED_BACKWARD = True
    for a, b in zip(gt, ge):
        assert maxdiff(a, b) < 1e-4


def test_fused_diagonal_family_matches_eager():
    """mamba2 (w = r = None) runs through the HAS_W=0 kernel specialization."""
    inputs = cuda_inputs(L=128, n=16, P=32, family="mamba2", seed=24)
    y1e, y2e, (S1e, Ome) = scan(*inputs, impl="chunked", chunk=64)
    y1f, y2f, (S1f, Omf) = scan(*inputs, impl="fused", chunk=64)
    assert maxdiff(y1e, y1f) < 1e-4
    assert maxdiff(y2e, y2f) < 1e-4
    assert maxdiff(Ome, Omf) < 1e-4


def test_fused_diagonal_grads_match_eager():
    base = cuda_inputs(L=128, n=16, P=32, family="mamba2", seed=26)

    def run(impl):
        inputs = [None if t is None else t.clone().requires_grad_(True)
                  for t in base]
        y1, y2, (S1, Om) = scan(*inputs, impl=impl, chunk=64)
        (y1.square().sum() + y2.square().sum() + Om.square().sum()).backward()
        return [None if t is None else t.grad for t in inputs]

    for ge, gf in zip(run("chunked"), run("fused")):
        if ge is not None:
            assert maxdiff(ge, gf) < 1e-4


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
def test_fused_degree1_matches_eager(family):
    """Degree-1 arms (no qa/qb, DEG2=0 kernel) — forward and grads."""
    base = cuda_inputs(L=128, n=16, P=32, family=family, seed=41, degree2=False)

    def run(impl):
        inputs = [None if t is None else t.clone().requires_grad_(True)
                  for t in base]
        y1, y2, (S1, Om) = scan(*inputs, impl=impl, chunk=64)
        assert y2 is None and Om is None
        (y1.square().sum() + S1.square().sum()).backward()
        return y1, S1, [None if t is None else t.grad for t in inputs]

    y1e, S1e, ge = run("chunked")
    y1f, S1f, gf = run("fused")
    assert maxdiff(y1e, y1f) < 1e-4
    assert maxdiff(S1e, S1f) < 1e-4
    for a, b in zip(ge, gf):
        if a is not None:
            assert maxdiff(a, b) < 1e-4


def test_fused_fallback_paths():
    # n != 16 must fall back to eager, not crash
    inputs8 = cuda_inputs(L=64, n=8, P=8, family="gdn2", seed=25)
    y1b, y2b, _ = scan(*inputs8, impl="fused", chunk=64)
    y1e, y2e, _ = scan(*inputs8, impl="chunked", chunk=64)
    assert maxdiff(y1b, y1e) < 1e-5
