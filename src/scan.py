"""Step-2 scans for the (K⊗V) ⊕ (Λ²K⊗V) recurrence.

Per head (heads folded into batch), with state S1 [B, P, n] (rows = key
vectors per value channel) and antisymmetric Om [B, P, n, n]:

    S1_t = G_t S1_{t-1} + v_t ⊗ k_t
    Om_t = Λ²G_t(Om_{t-1}) + ½ (G_t S1_{t-1}) ∧ (v_t ⊗ k_t)
    y1_t = S1_t q_t                     [B, P]
    y2_t = qa_tᵀ Om_t qb_t              [B, P]   (qᵀ Om q ≡ 0, hence two queries)

Scan implementations:
- scan_reference: plain sequential loop over L. Ground truth for tests.
- scan_chunked:   Phase A accumulates chunk summaries (P prefix operator,
  Z1/Z2 zero-init group increments) with a C-step loop vectorized over
  batch × chunks, and stacks only per-position query pullbacks (never a
  per-position Om); phase B stitches chunk-start states sequentially over
  L/C chunks via the group action; phase C reconstructs all outputs in
  batched einsums. Diagonal-only transitions keep the prefix as a vector.
- scan_no_replay: bounded tiles of transported keys, signed-area
  derivatives from prefix totals, and a differentiable boundary scan.

Pass qa = qb = None for the degree-1-only control (no Om is ever formed).
"""
import torch
from torch.utils.checkpoint import checkpoint

from .algebra import apply_G, apply_lambda2, apply_lambda2_dense, bilinear, wedge

# Cache compiled loops across batches with the same transition family.
_COMPILE_CACHE = {}


def _maybe_compile(fn, enabled):
    if not enabled or not hasattr(torch, "compile"):
        return fn
    if fn.__name__ not in _COMPILE_CACHE:
        _COMPILE_CACHE[fn.__name__] = torch.compile(fn)
    return _COMPILE_CACHE[fn.__name__]


# Value-side decay (log_rho), rescale route only: the writes are divided by
# the running in-chunk product of rho. Below exp(-VD_RANGE) the fp32 backward
# starts losing the recent terms to denormals, so the route refuses.
VD_RANGE = 30.0


def _check_value_decay(log_rho, degree2):
    if log_rho is not None and degree2:
        raise NotImplementedError(
            "value-side decay is defined for the degree-1 state only")


def _zeros_state(B, P, n, degree2, like):
    S1 = torch.zeros(B, P, n, dtype=like.dtype, device=like.device)
    Om = torch.zeros(B, P, n, n, dtype=like.dtype, device=like.device) if degree2 else None
    return S1, Om


def scan_reference(log_alpha, w, r, k, v, q, qa=None, qb=None, state0=None,
                   log_rho=None):
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    degree2 = qa is not None
    _check_value_decay(log_rho, degree2)
    alpha = torch.exp(log_alpha)
    if state0 is None:
        S1, Om = _zeros_state(B, P, n, degree2, alpha)
    else:
        S1, Om = state0
    y1s, y2s = [], []
    for t in range(L):
        at = alpha[:, t]
        wt = None if w is None else w[:, t]
        rt = None if r is None else r[:, t]
        GS1 = apply_G(at, wt, rt, S1)
        if log_rho is not None:           # value-side decay of the old state
            GS1 = GS1 * torch.exp(log_rho[:, t]).unsqueeze(-1)
        bt = v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)          # [B, P, n]
        if degree2:
            Om = apply_lambda2(at, wt, rt, Om) + 0.5 * wedge(GS1, bt)
        S1 = GS1 + bt
        y1s.append((S1 * q[:, t].unsqueeze(-2)).sum(-1))
        if degree2:
            y2s.append(bilinear(qa[:, t], Om, qb[:, t]))
    y1 = torch.stack(y1s, dim=1)
    y2 = torch.stack(y2s, dim=1) if degree2 else None
    return y1, y2, (S1, Om)


def _phase_a_d1(alpha, w, r, k, v, q, rho=None):
    """Degree-1 chunk summaries + per-position pullbacks. All [B, NC, C, ·].

    rho [B, NC, C, P] (optional): value-side decay applied to the carried
    rows before each write, Z1 <- rho_j ⊙ (G_j Z1) + v_j ⊗ k_j."""
    B, NC, C, n = alpha.shape
    P = v.shape[-1]
    diag = w is None
    if diag:
        Pf = torch.ones(B, NC, n, dtype=alpha.dtype, device=alpha.device)
    else:
        Pf = torch.eye(n, dtype=alpha.dtype, device=alpha.device).expand(
            B, NC, n, n).clone()
    Z1 = torch.zeros(B, NC, P, n, dtype=alpha.dtype, device=alpha.device)
    qts, z1qs = [], []
    for j in range(C):
        aj = alpha[:, :, j]
        wj = None if diag else w[:, :, j]
        rj = None if diag else r[:, :, j]
        if diag:
            Pf = aj * Pf
        else:
            Pf = aj.unsqueeze(-1) * Pf
            Pf = Pf + wj.unsqueeze(-1) * (rj.unsqueeze(-2) @ Pf)
        Z1 = apply_G(aj, wj, rj, Z1)
        if rho is not None:
            Z1 = Z1 * rho[:, :, j].unsqueeze(-1)
        Z1 = Z1 + v[:, :, j].unsqueeze(-1) * k[:, :, j].unsqueeze(-2)
        qj = q[:, :, j]
        qts.append(Pf * qj if diag else (Pf * qj.unsqueeze(-1)).sum(-2))  # Pᵀq
        z1qs.append((Z1 * qj.unsqueeze(-2)).sum(-1))
    return torch.stack(qts, dim=2), torch.stack(z1qs, dim=2), Pf, Z1


def _phase_a_d2(alpha, w, r, k, v, q, qa, qb):
    """Degree-2 chunk summaries + per-position query pullbacks.

    Form the cross term from the transported prefix G_j Z1 and the new
    write b_j. Reversing the operands would flip the sign of the area.
    """
    B, NC, C, n = alpha.shape
    P = v.shape[-1]
    diag = w is None
    if diag:
        Pf = torch.ones(B, NC, n, dtype=alpha.dtype, device=alpha.device)
    else:
        Pf = torch.eye(n, dtype=alpha.dtype, device=alpha.device).expand(
            B, NC, n, n).clone()
    Z1 = torch.zeros(B, NC, P, n, dtype=alpha.dtype, device=alpha.device)
    Z2 = torch.zeros(B, NC, P, n, n, dtype=alpha.dtype, device=alpha.device)
    qts, qtas, qtbs = [], [], []
    z1qs, z1qas, z1qbs, s2qs = [], [], [], []
    for j in range(C):
        aj = alpha[:, :, j]
        wj = None if diag else w[:, :, j]
        rj = None if diag else r[:, :, j]
        if diag:
            Pf = aj * Pf
        else:
            Pf = aj.unsqueeze(-1) * Pf
            Pf = Pf + wj.unsqueeze(-1) * (rj.unsqueeze(-2) @ Pf)
        GZ1 = apply_G(aj, wj, rj, Z1)
        bj = v[:, :, j].unsqueeze(-1) * k[:, :, j].unsqueeze(-2)
        Z2 = apply_lambda2(aj, wj, rj, Z2) + 0.5 * wedge(GZ1, bj)
        Z1 = GZ1 + bj
        qj, qaj, qbj = q[:, :, j], qa[:, :, j], qb[:, :, j]
        if diag:
            qts.append(Pf * qj)
            qtas.append(Pf * qaj)
            qtbs.append(Pf * qbj)
        else:
            qts.append((Pf * qj.unsqueeze(-1)).sum(-2))
            qtas.append((Pf * qaj.unsqueeze(-1)).sum(-2))
            qtbs.append((Pf * qbj.unsqueeze(-1)).sum(-2))
        z1qs.append((Z1 * qj.unsqueeze(-2)).sum(-1))
        z1qas.append((Z1 * qaj.unsqueeze(-2)).sum(-1))
        z1qbs.append((Z1 * qbj.unsqueeze(-2)).sum(-1))
        s2qs.append(bilinear(qaj, Z2, qbj))

    def stack2(xs):
        return torch.stack(xs, dim=2)

    return (stack2(qts), stack2(qtas), stack2(qtbs),
            stack2(z1qs), stack2(z1qas), stack2(z1qbs), stack2(s2qs),
            Pf, Z1, Z2)


_FUSED_FALLBACK_WARNED = False


def scan_chunked(log_alpha, w, r, k, v, q, qa=None, qb=None, state0=None,
                 chunk=64, use_checkpoint=False, use_compile=False,
                 phase_a="eager", log_rho=None, vd_route="auto"):
    """log_rho [B, L, P] (optional, degree-1 only): value-side state decay
    S_t = G_t S_{t-1} Diag(rho_t) + k_t z_t^T. Two routes, same result:

    - "exact" (default via "auto"): Phase A applies rho inside its loop --
      the fused kernel when available (HAS_RHO), else the eager loop. No
      division anywhere, so any rho in [0, 1] is safe.
    - "rescale": kernel-free. With g_j the running product of rho inside a
      chunk, S~ = S Diag(g)^-1 obeys the baseline recurrence with values
      z_j / g_j, so the unmodified Phase A is fed z / g and its outputs are
      multiplied back by g. g is folded into the true state at every chunk
      boundary (Phase B). Exact in exact arithmetic, but it needs
      exp(-sum log rho) to stay representable inside one chunk, and trained
      gates do not respect that (measured on enwik8: past exp(-VD_RANGE)
      within ~130 steps). Kept as an independent check on the exact route;
      inputs outside VD_RANGE raise FloatingPointError.
    """
    B, L, n = log_alpha.shape
    P = v.shape[-1]
    degree2 = qa is not None
    _check_value_decay(log_rho, degree2)
    if L % chunk != 0:
        raise ValueError(f"L={L} not divisible by chunk={chunk}")
    NC, C = L // chunk, chunk
    diag = w is None

    def rs(x, d):
        return None if x is None else x.reshape(B, NC, C, d)

    alpha = torch.exp(log_alpha).reshape(B, NC, C, n)
    fused = fused_avail = False
    if phase_a == "fused":
        from .fused import fused_supported, phase_a_fused
        fused = fused_avail = fused_supported(w, r, qa, alpha)

    gcum = gend = rho = None
    v_in = rs(v, P)
    if log_rho is not None:
        lr = log_rho.reshape(B, NC, C, P)
        cum = lr.cumsum(dim=2)                  # in-chunk, inclusive
        gcum = torch.exp(cum)                   # [B, NC, C, P]
        gend = gcum[:, :, -1]                   # [B, NC, P]
        if vd_route == "auto":
            vd_route = "exact"
        if vd_route == "rescale":
            if not bool(cum.detach().min() >= -VD_RANGE):
                raise FloatingPointError(
                    "value-decay rescale route: in-chunk decay exceeds "
                    f"exp(-{VD_RANGE:g}); use vd_route='exact'")
            v_in = v_in * torch.exp(-cum)
        elif vd_route == "exact":
            rho = torch.exp(lr)
        else:
            raise ValueError(f"unknown vd_route {vd_route!r}")

    args = (alpha, rs(w, n), rs(r, n), rs(k, n), v_in, rs(q, n))
    if degree2:
        args = args + (rs(qa, n), rs(qb, n))
        fn = _phase_a_d2
    else:
        fn = _phase_a_d1

    if phase_a == "fused":
        if fused:
            # the fused kernel always returns a dense chunk operator, so
            # phases B/C must take the dense branch even for diagonal families
            diag = False
        elif not fused_avail:
            global _FUSED_FALLBACK_WARNED
            if not _FUSED_FALLBACK_WARNED:
                import sys
                print("[scan] fused phase A unsupported for this call "
                      "(needs CUDA and key_dim=16) — falling back to eager",
                      file=sys.stderr)
                _FUSED_FALLBACK_WARNED = True

    if fused:
        outs = phase_a_fused(*(args if degree2 else args + (None, None)),
                             rho)
    else:
        if rho is not None:
            args = args + (rho,)
        fn = _maybe_compile(fn, use_compile)
        needs_grad = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad for t in args)
        if use_checkpoint and needs_grad:
            outs = checkpoint(fn, *args, use_reentrant=False,
                              preserve_rng_state=False)
        else:
            outs = fn(*args)
    if degree2:
        qt, qta, qtb, z1q, z1qa, z1qb, s2q, Pc, Z1c, Z2c = outs
    else:
        qt, z1q, Pc, Z1c = outs
    if vd_route == "rescale" and log_rho is not None:
        z1q = z1q * gcum                        # undo the 1/g on the writes
        Z1c = Z1c * gend.unsqueeze(-1)

    # Phase B: chunk-start states via the group action, sequential over NC only.
    if state0 is None:
        S1, Om = _zeros_state(B, P, n, degree2, alpha)
    else:
        S1, Om = state0
    starts_k, starts_o = [], []
    for c in range(NC):
        starts_k.append(S1)
        if degree2:
            starts_o.append(Om)
        if diag:
            PS1 = Pc[:, c].unsqueeze(-2) * S1
            if degree2:
                POm = Om * (Pc[:, c].unsqueeze(-1) * Pc[:, c].unsqueeze(-2)).unsqueeze(-3)
        else:
            PS1 = S1 @ Pc[:, c].transpose(-1, -2)
            if degree2:
                POm = apply_lambda2_dense(Pc[:, c], Om)
                # Dense conjugation is the only source of antisymmetry drift.
                POm = 0.5 * (POm - POm.transpose(-1, -2))
        if degree2:
            Om = POm + Z2c[:, c] + 0.5 * wedge(PS1, Z1c[:, c])
        if gend is not None:                    # fold the chunk's decay in
            PS1 = PS1 * gend[:, c].unsqueeze(-1)
        S1 = PS1 + Z1c[:, c]

    st_k = torch.stack(starts_k, dim=1)                     # [B, NC, P, n]

    # Phase C: per-position outputs from pullbacks; no per-position Om exists.
    y1 = torch.einsum("bcpn,bcjn->bcjp", st_k, qt)
    if gcum is not None:
        y1 = y1 * gcum
    y1 = y1 + z1q
    if degree2:
        st_o = torch.stack(starts_o, dim=1)                 # [B, NC, P, n, n]
        tmp = torch.einsum("bcpnm,bcjm->bcjpn", st_o, qtb)
        t1 = torch.einsum("bcjpn,bcjn->bcjp", tmp, qta)
        ka = torch.einsum("bcpn,bcjn->bcjp", st_k, qta)
        kb = torch.einsum("bcpn,bcjn->bcjp", st_k, qtb)
        y2 = t1 + s2q + 0.5 * (ka * z1qb - z1qa * kb)
        y2 = y2.reshape(B, L, P)
    else:
        y2 = None
    return y1.reshape(B, L, P), y2, (S1, Om)


def no_replay_supported(log_alpha, w, r, k, v, q, qa, qb, state0=None):
    """Check actual scan tensors after projection, head folding and autocast."""
    if (not k.is_cuda or k.ndim != 3 or k.shape[-1] != 16
            or v.ndim != 3 or v.shape[-1] != 32 or w is None or r is None
            or qa is None or qb is None):
        return False
    tensors = (log_alpha, w, r, k, v, q, qa, qb, *(state0 or ()))
    if any(x is None or x.device != k.device or x.dtype != torch.float32 for x in tensors):
        return False
    from .fused import HAS_TRITON
    if not HAS_TRITON:
        return False
    # Avoid loading the optional module on older builds without its APIs.
    import triton.language as tl
    return hasattr(tl, "cumsum") and hasattr(getattr(torch, "compiler", None), "disable")


def _validate_no_replay(log_alpha, w, r, k, v, q, qa, qb, state0):
    if k.ndim != 3 or min(k.shape) < 1:
        raise ValueError("Expected nonempty [B,L,n] keys")
    batch, length, n = k.shape
    if (v.ndim != 3 or v.shape[:2] != (batch, length)
            or any(x is None or x.shape != k.shape for x in (log_alpha, q, qa, qb))
            or (w is None) != (r is None)
            or (w is not None and (w.shape != k.shape or r.shape != k.shape))):
        raise ValueError("Expected two area queries and matching scan dimensions")
    p = v.shape[-1]
    if state0 is not None and (len(state0) != 2 or any(t is None for t in state0)
                               or state0[0].shape != (batch, p, n)
                               or state0[1].shape != (batch, p, n, n)):
        raise ValueError("Expected state shapes [B,P,n] and [B,P,n,n]")


def scan_no_replay(log_alpha, w, r, k, v, q, qa, qb, state0=None, chunk=32,
                   return_state=True):
    """Explicit signed-area scan with sequential reference fallback."""
    return scan(log_alpha, w, r, k, v, q, qa, qb, state0, impl="no_replay",
                chunk=chunk, return_state=return_state)


def scan(log_alpha, w, r, k, v, q, qa=None, qb=None, state0=None,
         impl="auto", chunk=64, use_checkpoint=False, use_compile=False,
         log_rho=None, vd_route="auto", *, fallback="chunked", return_state=True):
    """Prefer no_replay where supported. Explicit backends retain their semantics.

    The mixer omits terminal state so a short, independent input needs no
    matrix state. Direct callers get the differentiable carry by default.
    """
    if (qa is None) != (qb is None):
        raise ValueError("qa and qb must either both be present or both be absent")
    args = (log_alpha, w, r, k, v, q, qa, qb, state0)
    if impl in ("auto", "no_replay"):
        if chunk < 1:
            raise ValueError("chunk must be positive")
        if impl == "auto" and fallback not in ("chunked", "fused"):
            raise ValueError(f"unknown fallback {fallback!r}")
        _check_value_decay(log_rho, qa is not None)
        supported = no_replay_supported(*args)
        if supported or impl == "no_replay":
            _validate_no_replay(*args)
        if supported:
            from .no_replay import scan_no_replay as cuda_scan
            with torch.cuda.device(k.device):
                return cuda_scan(*args, chunk, return_state)
        # The legacy tiled scans require full chunks. Keep arbitrary lengths
        # usable on CPU and when moving a model off a supported accelerator.
        if impl == "no_replay" or k.shape[1] % chunk:
            impl = "reference"
        elif fallback == "fused" and log_alpha.dtype != torch.float32:
            impl = "chunked"  # The older fused kernels also require FP32.
        else:
            impl = fallback

    if impl == "reference":
        result = scan_reference(*args, log_rho=log_rho)
    elif impl in ("chunked", "fused"):
        result = scan_chunked(*args, chunk=chunk, use_checkpoint=use_checkpoint,
                              use_compile=use_compile and impl == "chunked",
                              phase_a="fused" if impl == "fused" else "eager",
                              log_rho=log_rho, vd_route=vd_route)
    elif log_rho is not None:
        raise NotImplementedError(f"value-side decay is not wired for impl {impl!r}")
    elif impl == "matmul":
        # tensor-core-ready SSD/GLA-style form: diagonal families directly,
        # rank-one/delta-rule families via the WY/UT transform.
        if w is None:
            from .matmul_scan import scan_matmul_diag
            result = scan_matmul_diag(log_alpha, k, v, q, qa, qb, state0, chunk=chunk)
        else:
            from .matmul_scan import scan_matmul_wy
            result = scan_matmul_wy(*args, chunk=chunk)
    else:
        raise ValueError(f"unknown impl {impl!r}")
    return result if return_state else (result[0], result[1], None)
