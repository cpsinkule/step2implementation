"""fp64 identities for the exterior-square algebra (rtol/atol 1e-12 discipline)."""
import torch

from src.algebra import (
    act,
    apply_G,
    apply_lambda2,
    apply_lambda2_dense,
    bilinear,
    compose,
    dense_G,
    lambda2_matrix,
    pack,
    wedge,
)

N, P, B = 6, 3, 2
close = dict(rtol=1e-12, atol=1e-12)


def rand(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64)


def antisym(*shape, seed=0):
    A = rand(*shape, seed=seed)
    return A - A.transpose(-1, -2)


def factored(seed=0):
    g = torch.Generator().manual_seed(seed)
    alpha = torch.rand(B, N, generator=g, dtype=torch.float64) * 0.5 + 0.5
    k = torch.randn(B, N, generator=g, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    beta = 2.0 * torch.rand(B, 1, generator=g, dtype=torch.float64)
    gamma = torch.rand(B, N, generator=g, dtype=torch.float64)
    return alpha, -beta * k, gamma * k


def test_wedge_is_alternating():
    a, b = rand(B, P, N, seed=1), rand(B, P, N, seed=2)
    torch.testing.assert_close(wedge(a, b), -wedge(b, a), **close)
    assert wedge(a, a).abs().max() == 0.0    # exact zero, bitwise


def test_factored_lambda2_matches_dense_conjugation():
    alpha, w, r = factored(seed=3)
    Om = antisym(B, P, N, N, seed=4)
    G = dense_G(alpha, w, r)
    torch.testing.assert_close(
        apply_lambda2(alpha, w, r, Om), apply_lambda2_dense(G, Om), **close)


def test_factored_lambda2_requires_antisymmetry():
    # On a symmetric matrix the rᵀMr = 0 shortcut is invalid: the two must differ.
    alpha, w, r = factored(seed=5)
    S = rand(B, P, N, N, seed=6)
    S = S + S.transpose(-1, -2)
    G = dense_G(alpha, w, r)
    diff = (apply_lambda2(alpha, w, r, S) - apply_lambda2_dense(G, S)).abs().max()
    assert diff > 1e-6


def test_lambda2_intertwines_wedge():
    # Λ²G(a∧b) = (Ga)∧(Gb) for arbitrary dense G and for the factored family.
    a, b = rand(B, P, N, seed=7), rand(B, P, N, seed=8)
    G = rand(B, N, N, seed=9)
    Ga, Gb = a @ G.transpose(-1, -2), b @ G.transpose(-1, -2)
    torch.testing.assert_close(
        apply_lambda2_dense(G, wedge(a, b)), wedge(Ga, Gb), **close)

    alpha, w, r = factored(seed=10)
    Ga = apply_G(alpha, w, r, a)
    Gb = apply_G(alpha, w, r, b)
    torch.testing.assert_close(
        apply_lambda2(alpha, w, r, wedge(a, b)), wedge(Ga, Gb), **close)


def test_apply_G_matches_dense():
    alpha, w, r = factored(seed=11)
    X = rand(B, P, N, seed=12)
    G = dense_G(alpha, w, r)
    torch.testing.assert_close(
        apply_G(alpha, w, r, X), X @ G.transpose(-1, -2), **close)


def test_lambda2_matrix_functorial():
    G1, G2 = rand(N, N, seed=13), rand(N, N, seed=14)
    torch.testing.assert_close(
        lambda2_matrix(G2 @ G1), lambda2_matrix(G2) @ lambda2_matrix(G1), **close)
    # Coordinatized action agrees with conjugation.
    Om = antisym(1, N, N, seed=15).squeeze(0)
    lhs = pack((G1 @ Om @ G1.T).unsqueeze(0), N).squeeze(0)
    rhs = lambda2_matrix(G1) @ pack(Om.unsqueeze(0), N).squeeze(0)
    torch.testing.assert_close(lhs, rhs, **close)


def test_group_action_and_associativity():
    def element(seed):
        return (rand(B, N, N, seed=seed), rand(B, P, N, seed=seed + 50),
                antisym(B, P, N, N, seed=seed + 100))

    g1, g2, g3 = element(20), element(21), element(22)
    s = (rand(B, P, N, seed=23), antisym(B, P, N, N, seed=24))

    torch.testing.assert_close(
        act(compose(g2, g1), s)[0], act(g2, act(g1, s))[0], **close)
    torch.testing.assert_close(
        act(compose(g2, g1), s)[1], act(g2, act(g1, s))[1], **close)

    left = compose(g3, compose(g2, g1))
    right = compose(compose(g3, g2), g1)
    for lhs, rhs in zip(left, right):
        torch.testing.assert_close(lhs, rhs, **close)


def test_bilinear_vanishes_on_diagonal():
    Om = antisym(B, P, N, N, seed=30)
    q = rand(B, N, seed=31)
    assert bilinear(q, Om, q).abs().max() < 1e-12


def test_gdn2_apply_G_matches_paper_eq10():
    """Our S is paper Sᵀ: S ← S D (I − e kᵀ) + z kᵀ, e=b⊙k, z=w⊙v."""
    n, P, Bb = 5, 4, 3
    g = torch.Generator().manual_seed(40)
    alpha = torch.rand(Bb, n, generator=g) * 0.5 + 0.5
    k = torch.randn(Bb, n, generator=g)
    k = k / k.norm(dim=-1, keepdim=True)
    b = torch.rand(Bb, n, generator=g)
    wg = torch.rand(Bb, P, generator=g)
    v = torch.randn(Bb, P, generator=g)
    S = torch.randn(Bb, P, n, generator=g)
    e, z = b * k, wg * v
    D = torch.diag_embed(alpha)
    identity = torch.eye(n).expand(Bb, n, n)
    Sp = S.transpose(-1, -2)
    paper = ((identity - k.unsqueeze(-1) * e.unsqueeze(-2)) @ (D @ Sp)
             + k.unsqueeze(-1) * z.unsqueeze(-2))
    got = apply_G(alpha, -k, e, S) + z.unsqueeze(-1) * k.unsqueeze(-2)
    torch.testing.assert_close(got, paper.transpose(-1, -2), atol=1e-6, rtol=1e-6)
