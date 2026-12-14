"""Value-side additions to the degree-1 GDN2 block (Test 1 arms A1-A3).

Both use one gate per value channel per head,

    rho_t = sigmoid(u_t),   u_t = W x_t + b   in (0, 1)^P.

A1, centred write. A running mean of the written values,

    c_t = rho_t * c_{t-1} + (1 - rho_t) * z_t,   c_0 = 0,

is subtracted from the next write: the kernel receives z_t - g * c_{t-1}
with g learned and initialised to 0. c does not depend on the recurrent
state, so it is a plain prefix scan (`ema_prefix`) ahead of the kernel.

A2, value-side state decay. S_t = G_t S_{t-1} Diag(rho_t) + k_t z_t^T; the
scan side lives in src/scan.py (`log_rho=`).

Neutral settings: g = 0 (A1) and rho = 1 (A2) reproduce the baseline.
"""
import math

import torch
import torch.nn.functional as F


def rho_bias(P, timescales=(10.0, 1e4)):
    """Logit bias giving timescales 1/(1 - rho) log-spaced over the P value
    channels: rho = 1 - 1/tau  =>  logit(rho) = log(tau - 1)."""
    lo, hi = timescales
    if lo <= 1.0:
        raise ValueError("timescales must exceed 1 token")
    tau = torch.logspace(math.log10(lo), math.log10(hi), P,
                         dtype=torch.float64)
    return torch.log(tau - 1.0)


def ema_reference(u, z):
    """Sequential oracle. u, z [..., L, P] -> c [..., L, P] (c_t, inclusive)."""
    rho, one_minus = torch.sigmoid(u), torch.sigmoid(-u)
    c = torch.zeros_like(z[..., 0, :])
    out = []
    for t in range(z.shape[-2]):
        c = rho[..., t, :] * c + one_minus[..., t, :] * z[..., t, :]
        out.append(c)
    return torch.stack(out, dim=-2)


def ema_prefix(u, z):
    """c_t = rho_t c_{t-1} + (1 - rho_t) z_t by a doubling prefix scan.

    Each step is the affine map c -> a_t c + b_t; composing windows of
    doubling width needs log2(L) elementwise passes and no division, so it
    is exact for any rho in [0, 1] (a cumulative-product form would
    underflow). u, z [..., L, P]; the scan runs over dim -2.
    """
    a = torch.sigmoid(u)
    b = torch.sigmoid(-u) * z            # 1 - sigmoid(u) without cancellation
    L = z.shape[-2]
    d = 1
    while d < L:
        pad = list(a.shape)
        pad[-2] = d
        a_prev = torch.cat([a.new_ones(pad), a[..., :-d, :]], dim=-2)
        b_prev = torch.cat([b.new_zeros(pad), b[..., :-d, :]], dim=-2)
        b = a * b_prev + b
        a = a * a_prev
        d *= 2
    return b


try:
    import triton
    import triton.language as tl
    HAS_TRITON = torch.cuda.is_available()
except ImportError:          # pragma: no cover
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _ema_fwd_kernel(a_ptr, b_ptr, c_ptr, L, CH, BLK: tl.constexpr):
        """c_t = a_t c_{t-1} + b_t over [N, L, CH]; one program per
        (sequence, channel block), the L-loop carried in registers."""
        base = tl.program_id(0) * L * CH
        offs = tl.program_id(1) * BLK + tl.arange(0, BLK)
        mask = offs < CH
        c = tl.zeros([BLK], dtype=tl.float32)
        for t in range(L):
            at = tl.load(a_ptr + base + t * CH + offs, mask=mask, other=0.0)
            bt = tl.load(b_ptr + base + t * CH + offs, mask=mask, other=0.0)
            c = at * c + bt
            tl.store(c_ptr + base + t * CH + offs, c, mask=mask)

    @triton.jit
    def _ema_bwd_kernel(a_ptr, cprev_ptr, dc_ptr, da_ptr, db_ptr, L, CH,
                        BLK: tl.constexpr):
        """Adjoint: lam_t = dc_t + a_{t+1} lam_{t+1}; db_t = lam_t;
        da_t = lam_t c_{t-1}."""
        base = tl.program_id(0) * L * CH
        offs = tl.program_id(1) * BLK + tl.arange(0, BLK)
        mask = offs < CH
        lam = tl.zeros([BLK], dtype=tl.float32)
        for tt in range(L):
            off = base + (L - 1 - tt) * CH + offs
            lam = lam + tl.load(dc_ptr + off, mask=mask, other=0.0)
            tl.store(db_ptr + off, lam, mask=mask)
            cp = tl.load(cprev_ptr + off, mask=mask, other=0.0)
            tl.store(da_ptr + off, lam * cp, mask=mask)
            lam = lam * tl.load(a_ptr + off, mask=mask, other=0.0)


def _shift(c):
    """c_{t-1} along dim -2, zero at t = 0."""
    return F.pad(c[..., :-1, :], (0, 0, 1, 0))


class _EmaScan(torch.autograd.Function):
    """Sequential affine scan c_t = a_t c_{t-1} + b_t as one kernel launch
    (fp32 CUDA, [N, L, CH] contiguous)."""
    BLK = 64

    @staticmethod
    def forward(ctx, a, b):
        N, L, CH = a.shape
        c = torch.empty_like(a)
        _ema_fwd_kernel[(N, -(-CH // _EmaScan.BLK))](
            a, b, c, L, CH, BLK=_EmaScan.BLK)
        ctx.save_for_backward(a, c)
        return c

    @staticmethod
    def backward(ctx, dc):
        a, c = ctx.saved_tensors
        N, L, CH = a.shape
        da, db = torch.empty_like(a), torch.empty_like(a)
        _ema_bwd_kernel[(N, -(-CH // _EmaScan.BLK))](
            a, _shift(c).contiguous(), dc.contiguous().float(), da, db,
            L, CH, BLK=_EmaScan.BLK)
        return da, db


def _no_dynamo(fn):
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    return disable(fn) if disable is not None else fn


@_no_dynamo
def ema_fused(u, z):
    """ema_prefix by one sequential kernel. u, z [N, L, CH] fp32 CUDA."""
    a = torch.sigmoid(u).contiguous()
    b = (torch.sigmoid(-u) * z).contiguous()
    if a.numel() >= 2 ** 31:
        raise ValueError("ema_fused: tensor too large for int32 offsets")
    return _EmaScan.apply(a, b)


def ema_fused_supported(u):
    return HAS_TRITON and u.is_cuda and u.dtype == torch.float32


def centred_values(u, z, gain, impl="auto"):
    """A1 write values z_t - gain * c_{t-1}. u, z [B, L, H, P]; gain [H, P].

    impl: "reference" (sequential loop), "prefix" (doubling scan, any
    device/dtype), "fused" (one Triton launch), "auto" (fused when it
    applies, else prefix).
    """
    B, L, H, P = z.shape
    if impl == "auto":
        impl = "fused" if ema_fused_supported(u) else "prefix"
    if impl == "fused":
        c = ema_fused(u.reshape(B, L, H * P), z.reshape(B, L, H * P))
        c_prev = _shift(c).view(B, L, H, P)
    else:
        zl, ul = z.transpose(1, 2), u.transpose(1, 2)   # [B, H, L, P]
        c = (ema_reference if impl == "reference" else ema_prefix)(ul, zl)
        c_prev = _shift(c).transpose(1, 2)
    return z - gain * c_prev
