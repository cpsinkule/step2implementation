"""Two-implementation discipline: sequential reference vs chunked, fp32 < 1e-4."""
import pytest
import torch

from src.scan import scan, scan_chunked, scan_reference

TOL = 1e-4


def make_inputs(B=2, L=128, n=16, P=8, family="gdn2", seed=0,
                dtype=torch.float32, degree2=True):
    """Operating-regime inputs: decays in (0.74, 1], unit keys, small writes."""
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
    else:  # gdn2: paper erase I − k(b⊙k)ᵀ, write is the v the caller passes
        b = torch.rand(B, L, n, generator=g, dtype=dtype)
        w, r = -k, b * k
    v = 0.1 * rnd(B, L, P)
    q, qa, qb = 0.1 * rnd(B, L, n), 0.1 * rnd(B, L, n), 0.1 * rnd(B, L, n)
    if not degree2:
        qa = qb = None
    return log_alpha, w, r, k, v, q, qa, qb


def maxdiff(a, b):
    return (a - b).abs().max().item()


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
@pytest.mark.parametrize("L,chunk", [(64, 64), (128, 64), (256, 64), (128, 32)])
def test_reference_vs_chunked(family, L, chunk):
    # zlib.crc32, not hash(): str hashing is salted per process (PYTHONHASHSEED),
    # which would make test inputs non-reproducible across runs.
    import zlib
    seed = zlib.crc32(f"{family}-{L}-{chunk}".encode())
    inputs = make_inputs(L=L, family=family, seed=seed)
    y1r, y2r, (S1r, Omr) = scan_reference(*inputs)
    y1c, y2c, (S1c, Omc) = scan_chunked(*inputs, chunk=chunk)
    assert maxdiff(y1r, y1c) < TOL
    assert maxdiff(y2r, y2c) < TOL
    assert maxdiff(S1r, S1c) < TOL
    assert maxdiff(Omr, Omc) < TOL


@pytest.mark.parametrize("family", ["mamba2", "gdn2"])
def test_degree1_only_path(family):
    inputs = make_inputs(L=128, family=family, degree2=False, seed=3)
    y1r, y2r, (S1r, Omr) = scan_reference(*inputs)
    y1c, y2c, (S1c, Omc) = scan_chunked(*inputs, chunk=32)
    assert y2r is None and y2c is None and Omr is None and Omc is None
    assert maxdiff(y1r, y1c) < TOL
    assert maxdiff(S1r, S1c) < TOL


def test_chunk_size_invariance():
    inputs = make_inputs(L=128, seed=4)
    outs = [scan_chunked(*inputs, chunk=c) for c in (16, 64, 128)]
    for y1, y2, _ in outs[1:]:
        assert maxdiff(outs[0][0], y1) < TOL
        assert maxdiff(outs[0][1], y2) < TOL


def test_carried_state():
    B, n, P = 2, 16, 8
    g = torch.Generator().manual_seed(5)
    S1_0 = torch.randn(B, P, n, generator=g)
    A = torch.randn(B, P, n, n, generator=g)
    Om_0 = A - A.transpose(-1, -2)
    inputs = make_inputs(B=B, L=128, n=n, P=P, seed=6)
    y1r, y2r, (S1r, Omr) = scan_reference(*inputs, state0=(S1_0, Om_0))
    y1c, y2c, (S1c, Omc) = scan_chunked(*inputs, state0=(S1_0, Om_0), chunk=32)
    assert maxdiff(y1r, y1c) < TOL
    assert maxdiff(y2r, y2c) < TOL
    assert maxdiff(Omr, Omc) < TOL


@pytest.mark.parametrize("impl", ["reference", "chunked"])
def test_antisymmetry_preserved(impl):
    inputs = make_inputs(L=256, seed=7)
    _, _, (_, Om) = scan(*inputs, impl=impl, chunk=64)
    drift = (Om + Om.transpose(-1, -2)).abs().max().item()
    assert drift < 1e-5


def test_order_sensitivity_wedge_sign():
    """G ≡ I, L = 2: swapping the tokens leaves S1 unchanged and negates Om."""
    B, n, P = 2, 8, 4
    g = torch.Generator().manual_seed(8)
    log_alpha = torch.zeros(B, 2, n)
    k = torch.randn(B, 2, n, generator=g)
    v = torch.randn(B, 2, P, generator=g)
    q = torch.randn(B, 2, n, generator=g)
    qa, qb = torch.randn(B, 2, n, generator=g), torch.randn(B, 2, n, generator=g)
    _, y2, (S1, Om) = scan_reference(log_alpha, None, None, k, v, q, qa, qb)
    flip = torch.tensor([1, 0])
    _, y2s, (S1s, Oms) = scan_reference(
        log_alpha, None, None, k[:, flip], v[:, flip], q, qa, qb)
    assert maxdiff(S1, S1s) < 1e-6
    assert maxdiff(Om, -Oms) < 1e-6
    assert maxdiff(y2[:, -1], -y2s[:, -1]) < 1e-6


def test_permutation_split():
    """G ≡ I: S1 is permutation-invariant, Om is not; gdn2: neither is."""
    B, L, n, P = 2, 64, 8, 4
    g = torch.Generator().manual_seed(9)
    k = torch.randn(B, L, n, generator=g)
    v = torch.randn(B, L, P, generator=g)
    q = torch.randn(B, L, n, generator=g)
    qa, qb = torch.randn(B, L, n, generator=g), torch.randn(B, L, n, generator=g)
    perm = torch.randperm(L, generator=g)

    zero = torch.zeros(B, L, n)
    _, _, (S1, Om) = scan_reference(zero, None, None, k, v, q, qa, qb)
    _, _, (S1p, Omp) = scan_reference(zero, None, None, k[:, perm], v[:, perm], q, qa, qb)
    assert maxdiff(S1, S1p) < 1e-4
    assert maxdiff(Om, Omp) > 1e-3

    log_alpha, w, r, k2, v2, q2, qa2, qb2 = make_inputs(B=B, L=L, n=n, P=P, seed=10)
    _, _, (S1a, _) = scan_reference(log_alpha, w, r, k2, v2, q2, qa2, qb2)
    _, _, (S1b, _) = scan_reference(
        log_alpha[:, perm], w[:, perm], r[:, perm], k2[:, perm], v2[:, perm],
        q2, qa2, qb2)
    assert maxdiff(S1a, S1b) > 1e-3


@pytest.mark.parametrize("impl,use_checkpoint",
                         [("reference", False), ("chunked", False), ("chunked", True)])
def test_gradients_finite(impl, use_checkpoint):
    inputs = list(make_inputs(L=64, seed=11))
    for i in range(len(inputs)):
        if inputs[i] is not None:
            inputs[i] = inputs[i].clone().requires_grad_(True)
    y1, y2, _ = scan(*inputs, impl=impl, chunk=32, use_checkpoint=use_checkpoint)
    (y1.square().sum() + y2.square().sum()).backward()
    for t in inputs:
        if t is not None:
            assert t.grad is not None and torch.isfinite(t.grad).all()


def test_checkpoint_grads_match():
    base = list(make_inputs(L=128, seed=12))

    def run(use_checkpoint):
        inputs = [None if t is None else t.clone().requires_grad_(True) for t in base]
        y1, y2, _ = scan_chunked(*inputs, chunk=32, use_checkpoint=use_checkpoint)
        (y1.square().sum() + y2.square().sum()).backward()
        return [None if t is None else t.grad for t in inputs]

    for ga, gb in zip(run(False), run(True)):
        if ga is not None:
            assert maxdiff(ga, gb) < 1e-5


def test_long_product_stability():
    """β pinned at 1.9, repeated key directions, L = 512: finite and bounded."""
    B, L, n, P = 2, 512, 16, 8
    g = torch.Generator().manual_seed(13)
    base = torch.randn(B, 1, n, generator=g)
    k = (base + 0.01 * torch.randn(B, L, n, generator=g))
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    log_alpha = -0.05 * torch.rand(B, L, n, generator=g)
    w = (-1.9 * k).requires_grad_(True)
    r = k.clone().requires_grad_(True)
    v = 0.1 * torch.randn(B, L, P, generator=g)
    q = qa = qb = 0.1 * torch.randn(B, L, n, generator=g)
    y1, y2, (S1, Om) = scan_chunked(log_alpha, w, r, k, v, q, qa, qb, chunk=64)
    (y1.square().sum() + y2.square().sum()).backward()
    assert torch.isfinite(y1).all() and torch.isfinite(y2).all()
    assert torch.isfinite(w.grad).all() and torch.isfinite(r.grad).all()
    assert Om.abs().max() < 1e3
