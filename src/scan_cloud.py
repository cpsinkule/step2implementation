"""Overwrite scans with retained chunk summaries and optional compiled readout.

The fused kernels are shared with scan_ow and scan_ow_frame. Unsupported
devices and key dimensions use the eager chunked implementation.
"""

import sys

import torch

from .cloud import call_maybe_compiled, cloud_env
from .scan_ow import _cross_xi, _cross_y2, _zeros_ow
from .scan_ow_frame import _cross_y2_frame

_CLOUD_FALLBACK_WARNED = False


def _fallback_warn(tag):
    global _CLOUD_FALLBACK_WARNED
    if not _CLOUD_FALLBACK_WARNED:
        print(f"[{tag}] cloud scan needs CUDA and key_dim=16 — falling "
              "back to eager chunked", file=sys.stderr)
        _CLOUD_FALLBACK_WARNED = True


def _phase_bc_ow_cloud(qt, qt2, z1q, probe, lam, Bloc, phi, Tm, Pc, Z1c,
                       Xi2c, v, S1, Xi, bv, diag, use_y1):
    """Chunk stitch, cloud profile (bool flags, compile-friendly)."""
    B, NC, C, _ = qt.shape
    P = v.shape[-1]
    L = NC * C
    v_rs = v.reshape(B, NC, C, P)
    bv_rs = None if use_y1 else bv.reshape(B, NC, C, P)
    y1s, y2s = [], []
    for c in range(NC):
        y1c = torch.einsum("bpn,bcn->bcp", S1, qt[:, c]) + z1q[:, c]
        bc = y1c if bv_rs is None else bv_rs[:, c]
        Qj = qt2[:, c].unsqueeze(-1) * qt2[:, c].unsqueeze(-2)
        ya = torch.einsum("bxnm,bjnm->bjx", Xi, Qj).reshape(B, C, P, P)
        y2_carried = torch.einsum("bjpq,bjq->bjp", ya, bc)
        y2_local = torch.einsum("bjpq,bjq->bjp", Bloc[:, c], bc)
        y2_cross = _cross_y2(S1, probe[:, c], lam[:, c], phi[:, c],
                             v_rs[:, c], bc)
        y1s.append(y1c)
        y2s.append(y2_carried + y2_local + y2_cross)
        if diag:
            pc = Pc[:, c]
            PS1 = pc.unsqueeze(-2) * S1
            PXi = Xi * (pc.unsqueeze(-1) * pc.unsqueeze(-2)).unsqueeze(-3)
        else:
            Gc = Pc[:, c]
            PS1 = S1 @ Gc.transpose(-1, -2)
            PXi = Gc.unsqueeze(-3) @ Xi @ Gc.transpose(-1, -2).unsqueeze(-3)
            PXi = 0.5 * (PXi + PXi.transpose(-1, -2))
            n = S1.shape[-1]
            PXi = PXi.reshape(B, P, P, n, n)
            PXi = 0.5 * (PXi - PXi.transpose(1, 2))
            PXi = PXi.reshape(B, P * P, n, n)
        Xi = PXi + Xi2c[:, c] + _cross_xi(S1, Tm[:, c], P)
        S1 = PS1 + Z1c[:, c]
    y1 = torch.stack(y1s, dim=1).reshape(B, L, P)
    y2 = torch.stack(y2s, dim=1).reshape(B, L, P)
    return y1, y2, S1, Xi


def _phase_bc_ow_frame_cloud(qt, rt, z1q, probe, lam, Bloc, phi_L, phi_R,
                             Tm, Pc, Z1c, Xi2c, v, S1, Xi, bv, diag, use_y1):
    """Chunk stitch, frame readout, cloud profile."""
    B, NC, C, _ = qt.shape
    P = v.shape[-1]
    L = NC * C
    v_rs = v.reshape(B, NC, C, P)
    bv_rs = None if use_y1 else bv.reshape(B, NC, C, P)
    y1s, y2s = [], []
    for c in range(NC):
        y1c = torch.einsum("bpn,bcn->bcp", S1, qt[:, c]) + z1q[:, c]
        bc = y1c if bv_rs is None else bv_rs[:, c]
        Qj = qt[:, c].unsqueeze(-1) * rt[:, c].unsqueeze(-2)
        ya = torch.einsum("bxnm,bjnm->bjx", Xi, Qj).reshape(B, C, P, P)
        y2_carried = torch.einsum("bjpq,bjq->bjp", ya, bc)
        y2_local = torch.einsum("bjpq,bjq->bjp", Bloc[:, c], bc)
        y2_cross = _cross_y2_frame(S1, probe[:, c], lam[:, c],
                                   phi_L[:, c], phi_R[:, c],
                                   v_rs[:, c], bc)
        y1s.append(y1c)
        y2s.append(y2_carried + y2_local + y2_cross)
        if diag:
            pc = Pc[:, c]
            PS1 = pc.unsqueeze(-2) * S1
            PXi = Xi * (pc.unsqueeze(-1) * pc.unsqueeze(-2)).unsqueeze(-3)
        else:
            Gc = Pc[:, c]
            PS1 = S1 @ Gc.transpose(-1, -2)
            PXi = Gc.unsqueeze(-3) @ Xi @ Gc.transpose(-1, -2).unsqueeze(-3)
            PXi = 0.5 * (PXi + PXi.transpose(-1, -2))
            n = S1.shape[-1]
            PXi = PXi.reshape(B, P, P, n, n)
            PXi = 0.5 * (PXi - PXi.transpose(1, 2))
            PXi = PXi.reshape(B, P * P, n, n)
        Xi = PXi + Xi2c[:, c] + _cross_xi(S1, Tm[:, c], P)
        S1 = PS1 + Z1c[:, c]
    y1 = torch.stack(y1s, dim=1).reshape(B, L, P)
    y2 = torch.stack(y2s, dim=1).reshape(B, L, P)
    return y1, y2, S1, Xi


def scan_ow_cloud(log_alpha, w, r, k, v, q, q2=None, bv=None, state0=None,
                  chunk=128, weight="ones"):
    cloud_env()
    if q2 is None:
        q2 = q
    from .fused_ow import fused_ow_supported, phase_a_ow_fused
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    if L % chunk != 0:
        raise ValueError(f"L={L} not divisible by chunk={chunk}")
    NC, C = L // chunk, chunk
    alpha = torch.exp(log_alpha).reshape(B, NC, C, n)
    if not fused_ow_supported(w, r, alpha):
        _fallback_warn("scan_ow_cloud")
        from .scan_ow import scan_ow_chunked
        return scan_ow_chunked(log_alpha, w, r, k, v, q, q2, bv, state0,
                               chunk=chunk, weight=weight)

    def rs(x, d):
        return None if x is None else x.reshape(B, NC, C, d)

    outs = phase_a_ow_fused(alpha, rs(w, n), rs(r, n), rs(k, n), rs(v, P),
                            rs(q, n), rs(q2, n), weight=weight)
    qt, qt2, z1q, probe, lam, Bloc, phi, T, Pc, Z1c, Xi2c = outs
    S1, Xi = _zeros_ow(B, P, n, alpha) if state0 is None else state0
    y1, y2, S1, Xi = call_maybe_compiled(
        _phase_bc_ow_cloud, qt, qt2, z1q, probe, lam, Bloc, phi, T, Pc,
        Z1c, Xi2c, v, S1, Xi, v if bv is None else bv, False, bv is None)
    return y1, y2, (S1, Xi)


def scan_ow_frame_cloud(log_alpha, w, r, k, v, q, r_query=None, bv=None,
                        state0=None, chunk=128, weight="ones"):
    cloud_env()
    if r_query is None:
        r_query = q
    from .fused_ow import fused_ow_supported
    from .fused_ow_frame import phase_a_ow_frame_fused
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    if L % chunk != 0:
        raise ValueError(f"L={L} not divisible by chunk={chunk}")
    NC, C = L // chunk, chunk
    alpha = torch.exp(log_alpha).reshape(B, NC, C, n)
    if not fused_ow_supported(w, r, alpha):
        _fallback_warn("scan_ow_frame_cloud")
        from .scan_ow_frame import scan_ow_frame_chunked
        return scan_ow_frame_chunked(log_alpha, w, r, k, v, q, r_query, bv,
                                     state0, chunk=chunk, weight=weight)

    def rs(x, d):
        return None if x is None else x.reshape(B, NC, C, d)

    outs = phase_a_ow_frame_fused(alpha, rs(w, n), rs(r, n), rs(k, n),
                                  rs(v, P), rs(q, n), rs(r_query, n),
                                  weight=weight)
    qt, rt, z1q, probe, lam, Bloc, phi_L, phi_R, T, Pc, Z1c, Xi2c = outs
    S1, Xi = _zeros_ow(B, P, n, alpha) if state0 is None else state0
    y1, y2, S1, Xi = call_maybe_compiled(
        _phase_bc_ow_frame_cloud, qt, rt, z1q, probe, lam, Bloc, phi_L,
        phi_R, T, Pc, Z1c, Xi2c, v, S1, Xi, v if bv is None else bv,
        False, bv is None)
    return y1, y2, (S1, Xi)
