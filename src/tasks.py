"""Signed area of a planar random walk.

For increments x_t and partial sums c_t, the running area is
½ Σ_t (c_{t−1,0} x_{t,1} − c_{t−1,1} x_{t,0}). Brownian scaling
keeps the time interval fixed. A fixed step standard deviation instead
extends the walk as the sequence grows.
"""

import torch


def make_signed_area_batch(gen, B, L, device="cpu", per_position=False,
                           step_std=None):
    """Draw a signed-area batch.

    ``step_std is None`` uses Brownian scaling ``L ** -0.5``. The unit
    Gaussians are drawn first so the same ``Generator`` seed at the same L
    yields identical directions under either law (paired Brownian vs same-σ).
    """
    std = float(L ** -0.5 if step_std is None else step_std)
    unit = torch.randn(B, L, 2, generator=gen)
    x = unit * std
    c = x.cumsum(dim=1)
    cprev = c - x
    cross = cprev[..., 0] * x[..., 1] - cprev[..., 1] * x[..., 0]
    if per_position:
        target = 0.5 * cross.cumsum(dim=1)               # running area [B, L]
    else:
        target = 0.5 * cross.sum(dim=1, keepdim=True)    # final area [B, 1]
    return x.to(device), target.to(device)


def task_loss(pred, target):
    """Mean squared error for final [B, 1] or running [B, L] targets."""
    if target.ndim == 2 and target.shape[1] == pred.shape[1]:
        return (pred.squeeze(-1) - target).square().mean()
    return (pred[:, -1] - target).square().mean()


def final_mse(pred, target):
    """pred [B, L, 1] -> MSE of the final position against target [B, 1]."""
    return (pred[:, -1] - target).square().mean()


def r2_final(pred, target):
    """R² of the final-position prediction (1 − MSE / Var)."""
    err = (pred[:, -1] - target).square().mean()
    var = (target - target.mean()).square().mean()
    return (1.0 - err / var.clamp_min(1e-12)).item()
