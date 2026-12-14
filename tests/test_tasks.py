"""Increment-scale laws for the signed-area task."""
import torch

from src.tasks import make_signed_area_batch


def test_brownian_scale_is_l_to_the_minus_half():
    gen = torch.Generator().manual_seed(0)
    x, _ = make_signed_area_batch(gen, B=2000, L=64)
    assert abs(x.std().item() - 64 ** -0.5) < 0.02


def test_same_sigma_keeps_step_std():
    gen = torch.Generator().manual_seed(1)
    x, _ = make_signed_area_batch(gen, B=2000, L=64, step_std=0.2)
    assert abs(x.std().item() - 0.2) < 0.02


def test_paired_seeds_share_unit_gaussians():
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    L = 16
    x_b, _ = make_signed_area_batch(g1, B=4, L=L)
    x_s, _ = make_signed_area_batch(g2, B=4, L=L, step_std=0.5)
    torch.testing.assert_close(x_b / (L ** -0.5), x_s / 0.5)


def test_eval_seeds_pair_across_laws():
    from src.train import make_eval_sets
    b = make_eval_sets((32,))
    s = make_eval_sets((32,), step_std=32 ** -0.5)
    # same law at train_L: identical tensors
    torch.testing.assert_close(b[32][0], s[32][0])
    s2 = make_eval_sets((32,), step_std=0.5)
    torch.testing.assert_close(b[32][0] / (32 ** -0.5), s2[32][0] / 0.5)
