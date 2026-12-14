"""Matmul-form diagonal scan vs the sequential reference (fwd + grads)."""
import pytest
import torch

from src.matmul_scan import scan_matmul_diag, scan_matmul_wy
from src.scan import scan, scan_reference
from tests.test_scan import make_inputs, maxdiff


def diag_inputs(**kw):
    log_alpha, w, r, k, v, q, qa, qb = make_inputs(family="mamba2", **kw)
    return log_alpha, k, v, q, qa, qb


@pytest.mark.parametrize("L,chunk", [(64, 64), (128, 64), (256, 64), (128, 32)])
def test_matmul_matches_reference(L, chunk):
    log_alpha, k, v, q, qa, qb = diag_inputs(L=L, n=16, P=8, seed=51)
    y1r, y2r, (S1r, Omr) = scan_reference(log_alpha, None, None, k, v, q, qa, qb)
    y1m, y2m, (S1m, Omm) = scan_matmul_diag(log_alpha, k, v, q, qa, qb,
                                            chunk=chunk)
    assert maxdiff(y1r, y1m) < 1e-4
    assert maxdiff(y2r, y2m) < 1e-4
    assert maxdiff(S1r, S1m) < 1e-4
    assert maxdiff(Omr, Omm) < 1e-4


def test_matmul_degree1_and_state0():
    g = torch.Generator().manual_seed(52)
    B, n, P = 2, 16, 8
    S1_0 = torch.randn(B, P, n, generator=g)
    A = torch.randn(B, P, n, n, generator=g)
    Om_0 = A - A.transpose(-1, -2)
    log_alpha, k, v, q, qa, qb = diag_inputs(B=B, L=128, n=n, P=P, seed=53)
    y1r, y2r, (S1r, Omr) = scan_reference(
        log_alpha, None, None, k, v, q, qa, qb, state0=(S1_0, Om_0))
    y1m, y2m, (S1m, Omm) = scan_matmul_diag(
        log_alpha, k, v, q, qa, qb, state0=(S1_0, Om_0), chunk=32)
    assert maxdiff(y2r, y2m) < 1e-4
    assert maxdiff(Omr, Omm) < 1e-4
    # degree-1 only
    y1r1, _, (S1r1, _) = scan_reference(log_alpha, None, None, k, v, q)
    y1m1, y2m1, (S1m1, Omm1) = scan_matmul_diag(log_alpha, k, v, q, chunk=32)
    assert y2m1 is None and Omm1 is None
    assert maxdiff(y1r1, y1m1) < 1e-4
    assert maxdiff(S1r1, S1m1) < 1e-4


def test_matmul_grads_match_reference():
    base = diag_inputs(L=128, n=16, P=8, seed=54)

    def run(fn, **kw):
        inputs = [t.clone().requires_grad_(True) for t in base]
        y1, y2, (S1, Om) = fn(*inputs, **kw)
        (y1.square().sum() + y2.square().sum() + Om.square().sum()).backward()
        return [t.grad for t in inputs]

    ref = run(lambda la, k, v, q, qa, qb: scan_reference(
        la, None, None, k, v, q, qa, qb))
    mm = run(scan_matmul_diag, chunk=32)
    for a, b in zip(ref, mm):
        assert maxdiff(a, b) < 1e-4


def wy_inputs(family="gdn2", **kw):
    log_alpha, w, r, k, v, q, qa, qb = make_inputs(family=family, **kw)
    return log_alpha, w, r, k, v, q, qa, qb


@pytest.mark.parametrize("family", ["gdn", "gdn2"])
@pytest.mark.parametrize("L,chunk", [(64, 64), (128, 64), (256, 64), (128, 32)])
def test_wy_matches_reference(family, L, chunk):
    inputs = wy_inputs(family=family, L=L, n=16, P=8, seed=61)
    y1r, y2r, (S1r, Omr) = scan_reference(*inputs)
    y1m, y2m, (S1m, Omm) = scan_matmul_wy(*inputs, chunk=chunk)
    assert maxdiff(y1r, y1m) < 1e-4
    assert maxdiff(y2r, y2m) < 1e-4
    assert maxdiff(S1r, S1m) < 1e-4
    assert maxdiff(Omr, Omm) < 1e-4


def test_wy_state0_and_degree1():
    g = torch.Generator().manual_seed(62)
    B, n, P = 2, 16, 8
    S1_0 = torch.randn(B, P, n, generator=g)
    A = torch.randn(B, P, n, n, generator=g)
    Om_0 = A - A.transpose(-1, -2)
    inputs = wy_inputs(family="gdn2", B=B, L=128, n=n, P=P, seed=63)
    y1r, y2r, (S1r, Omr) = scan_reference(*inputs, state0=(S1_0, Om_0))
    y1m, y2m, (S1m, Omm) = scan_matmul_wy(*inputs, state0=(S1_0, Om_0),
                                          chunk=32)
    assert maxdiff(y1r, y1m) < 1e-4
    assert maxdiff(y2r, y2m) < 1e-4
    assert maxdiff(Omr, Omm) < 1e-4
    la, w, r, k, v, q, qa, qb = inputs
    y1r1, _, (S1r1, _) = scan_reference(la, w, r, k, v, q)
    y1m1, y2m1, (S1m1, Om1) = scan_matmul_wy(la, w, r, k, v, q, chunk=32)
    assert y2m1 is None and Om1 is None
    assert maxdiff(y1r1, y1m1) < 1e-4
    assert maxdiff(S1r1, S1m1) < 1e-4


def test_wy_grads_match_reference():
    base = wy_inputs(family="gdn2", L=128, n=16, P=8, seed=64)

    def run(fn, **kw):
        inputs = [t.clone().requires_grad_(True) for t in base]
        y1, y2, (S1, Om) = fn(*inputs, **kw)
        (y1.square().sum() + y2.square().sum() + Om.square().sum()).backward()
        return [t.grad for t in inputs]

    ref = run(scan_reference)
    mm = run(scan_matmul_wy, chunk=32)
    for a, b in zip(ref, mm):
        assert maxdiff(a, b) < 1e-4


@pytest.mark.parametrize("family", ["mamba2", "gdn2"])
def test_fast_decay_does_not_overflow_masked_entries(family):
    inputs = list(make_inputs(B=1, L=128, n=4, P=3, family=family, seed=91))
    # One channel has a log-decay difference of 126 in the masked triangle.
    inputs[0][..., 0] = -2.0

    def run(impl):
        args = [x.clone().requires_grad_() if x is not None else None for x in inputs]
        y1, y2, (s1, omega) = scan(*args, impl=impl, chunk=64)
        outputs = (y1, y2, s1, omega)
        sum(t.square().sum() for t in outputs).backward()
        return (*outputs, *(x.grad for x in args if x is not None))

    for actual, expected in zip(run("matmul"), run("reference")):
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
