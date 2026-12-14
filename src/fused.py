"""Triton forward and reverse kernels for chunk summaries at key dimension 16.

A program owns a batch-head, a chunk, and a tile of value channels. HAS_W
specializes the transition and DEG2 selects whether to carry the area state.
The backward pass replays the forward states in batches to bound scratch space.
"""

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = torch.cuda.is_available()
except ImportError:          # pragma: no cover
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _phase_a_kernel(
        alpha_ptr, w_ptr, r_ptr, k_ptr, v_ptr, q_ptr, qa_ptr, qb_ptr,
        qt_ptr, qta_ptr, qtb_ptr, z1q_ptr, z1qa_ptr, z1qb_ptr, s2q_ptr,
        pc_ptr, z1c_ptr, z2c_ptr,
        pst_ptr, z1st_ptr, z2st_ptr, rho_ptr,
        NC, P,
        N: tl.constexpr, C: tl.constexpr, PB: tl.constexpr,
        STORE: tl.constexpr, HAS_W: tl.constexpr, DEG2: tl.constexpr,
        HAS_RHO: tl.constexpr,
    ):
        pid = tl.program_id(0)          # over BH * NC tiles
        pblk = tl.program_id(1)         # over value-channel blocks
        nblk = tl.num_programs(1)
        offs_n = tl.arange(0, N)
        offs_p = pblk * PB + tl.arange(0, PB)

        # per-(bh, nc) bases for [BH, NC, C, N] and [BH, NC, C, P] tensors
        base_n = pid * C * N
        base_p = pid * C * P
        # state-scratch bases (backward replay): Pst [T,C,N,N],
        # Z1st [T,NBLK,C,PB,N], Z2st [T,NBLK,C,PB,N,N]
        st1_base = (pid * nblk + pblk) * C * PB * N
        st2_base = (pid * nblk + pblk) * C * PB * N * N

        Pm = tl.where(offs_n[:, None] == offs_n[None, :], 1.0, 0.0)
        Z1 = tl.zeros([PB, N], dtype=tl.float32)
        if DEG2:
            Z2 = tl.zeros([PB, N, N], dtype=tl.float32)
        lp = tl.arange(0, PB)

        for j in range(C):
            if STORE:
                if pblk == 0:
                    tl.store(pst_ptr + pid * C * N * N + j * N * N
                             + offs_n[:, None] * N + offs_n[None, :], Pm)
                tl.store(z1st_ptr + st1_base + j * PB * N
                         + lp[:, None] * N + offs_n[None, :], Z1)
                if DEG2:
                    tl.store(z2st_ptr + st2_base + j * PB * N * N
                             + lp[:, None, None] * N * N
                             + offs_n[None, :, None] * N
                             + offs_n[None, None, :], Z2)
            aj = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kj = tl.load(k_ptr + base_n + j * N + offs_n)
            vj = tl.load(v_ptr + base_p + j * P + offs_p)

            # prefix operator: P <- (I + w rᵀ) diag(a) P   (column action)
            Pm = Pm * aj[:, None]
            # degree-1 increment: GZ1 = G Z1 (rows), then write b = v ⊗ k
            GZ1 = Z1 * aj[None, :]
            # degree-2: Λ²G(Z2) = M + (Mr) ∧ w, M = (a aᵀ) ⊙ Z2
            if DEG2:
                Z2 = Z2 * (aj[:, None] * aj[None, :])[None, :, :]
            if HAS_W:
                wj = tl.load(w_ptr + base_n + j * N + offs_n)
                rj = tl.load(r_ptr + base_n + j * N + offs_n)
                rP = tl.sum(Pm * rj[:, None], axis=0)
                Pm = Pm + wj[:, None] * rP[None, :]
                s = tl.sum(GZ1 * rj[None, :], axis=1)
                GZ1 = GZ1 + s[:, None] * wj[None, :]
                if DEG2:
                    Mr = tl.sum(Z2 * rj[None, None, :], axis=2)
                    Z2 = (Z2 + Mr[:, :, None] * wj[None, None, :]
                          - wj[None, :, None] * Mr[:, None, :])
            if HAS_RHO:
                # value-side decay of the carried rows (degree-1 only):
                # Z1 <- rho ⊙ (G Z1) + v ⊗ k
                rhoj = tl.load(rho_ptr + base_p + j * P + offs_p)
                GZ1 = GZ1 * rhoj[:, None]
            b = vj[:, None] * kj[None, :]
            if DEG2:
                Z2 = Z2 + 0.5 * (GZ1[:, :, None] * b[:, None, :]
                                 - b[:, :, None] * GZ1[:, None, :])
            Z1 = GZ1 + b

            # per-position query pullbacks (inclusive prefix)
            qj = tl.load(q_ptr + base_n + j * N + offs_n)
            if pblk == 0:
                tl.store(qt_ptr + base_n + j * N + offs_n,
                         tl.sum(Pm * qj[:, None], axis=0))
            tl.store(z1q_ptr + base_p + j * P + offs_p,
                     tl.sum(Z1 * qj[None, :], axis=1))
            if DEG2:
                qaj = tl.load(qa_ptr + base_n + j * N + offs_n)
                qbj = tl.load(qb_ptr + base_n + j * N + offs_n)
                if pblk == 0:
                    tl.store(qta_ptr + base_n + j * N + offs_n,
                             tl.sum(Pm * qaj[:, None], axis=0))
                    tl.store(qtb_ptr + base_n + j * N + offs_n,
                             tl.sum(Pm * qbj[:, None], axis=0))
                tl.store(z1qa_ptr + base_p + j * P + offs_p,
                         tl.sum(Z1 * qaj[None, :], axis=1))
                tl.store(z1qb_ptr + base_p + j * P + offs_p,
                         tl.sum(Z1 * qbj[None, :], axis=1))
                tl.store(s2q_ptr + base_p + j * P + offs_p,
                         tl.sum(tl.sum(Z2 * qaj[None, :, None], axis=1)
                                * qbj[None, :], axis=1))

        # chunk boundary summaries
        if pblk == 0:
            tl.store(pc_ptr + pid * N * N
                     + offs_n[:, None] * N + offs_n[None, :], Pm)
        tl.store(z1c_ptr + pid * P * N
                 + offs_p[:, None] * N + offs_n[None, :], Z1)
        if DEG2:
            tl.store(z2c_ptr + pid * P * N * N
                     + offs_p[:, None, None] * N * N
                     + offs_n[None, :, None] * N + offs_n[None, None, :], Z2)


    @triton.jit
    def _phase_a_bwd_kernel(
        # inputs (as in forward)
        alpha_ptr, w_ptr, r_ptr, k_ptr, v_ptr, q_ptr, qa_ptr, qb_ptr,
        # stored pre-step states from the replay pass
        pst_ptr, z1st_ptr, z2st_ptr,
        # upstream grads: stacks then chunk summaries
        dqt_ptr, dqta_ptr, dqtb_ptr, dz1q_ptr, dz1qa_ptr, dz1qb_ptr,
        ds2q_ptr, dpc_ptr, dz1c_ptr, dz2c_ptr,
        # output grads: per-block partials [NBLK,T,C,N] for shared inputs,
        # direct [T,C,P] for v
        da_ptr, dw_ptr, dr_ptr, dk_ptr, dv_ptr, dq_ptr, dqa_ptr, dqb_ptr,
        rho_ptr, drho_ptr,
        NC, P,
        N: tl.constexpr, C: tl.constexpr, PB: tl.constexpr,
        HAS_W: tl.constexpr, DEG2: tl.constexpr, HAS_RHO: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pblk = tl.program_id(1)
        nblk = tl.num_programs(1)
        T = tl.num_programs(0)
        offs_n = tl.arange(0, N)
        offs_p = pblk * PB + tl.arange(0, PB)
        lp = tl.arange(0, PB)
        base_n = pid * C * N
        base_p = pid * C * P
        st1_base = (pid * nblk + pblk) * C * PB * N
        st2_base = (pid * nblk + pblk) * C * PB * N * N
        # partial-buffer base for this (pblk, tile): [NBLK, T, C, N]
        part = (pblk * T + pid) * C * N

        # carried adjoints, initialized from the chunk-summary grads
        dP = tl.load(dpc_ptr + pid * N * N
                     + offs_n[:, None] * N + offs_n[None, :])
        dZ1 = tl.load(dz1c_ptr + pid * P * N
                      + offs_p[:, None] * N + offs_n[None, :])
        if DEG2:
            dZ2 = tl.load(dz2c_ptr + pid * P * N * N
                          + offs_p[:, None, None] * N * N
                          + offs_n[None, :, None] * N + offs_n[None, None, :])

        for jj in range(C):
            j = C - 1 - jj
            a = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kv = tl.load(k_ptr + base_n + j * N + offs_n)
            vv = tl.load(v_ptr + base_p + j * P + offs_p)
            qv = tl.load(q_ptr + base_n + j * N + offs_n)

            # ---- recompute the forward step from stored pre-states
            Ppre = tl.load(pst_ptr + pid * C * N * N + j * N * N
                           + offs_n[:, None] * N + offs_n[None, :])
            Z1pre = tl.load(z1st_ptr + st1_base + j * PB * N
                            + lp[:, None] * N + offs_n[None, :])
            P1 = Ppre * a[:, None]
            G1 = Z1pre * a[None, :]
            aa = a[:, None] * a[None, :]
            if HAS_W:
                wv = tl.load(w_ptr + base_n + j * N + offs_n)
                rv = tl.load(r_ptr + base_n + j * N + offs_n)
                rP = tl.sum(P1 * rv[:, None], axis=0)
                P2 = P1 + wv[:, None] * rP[None, :]
                s = tl.sum(G1 * rv[None, :], axis=1)
                GZ1 = G1 + s[:, None] * wv[None, :]
            else:
                P2 = P1
                GZ1 = G1
            if HAS_RHO:
                rhov = tl.load(rho_ptr + base_p + j * P + offs_p)
                GZ1u = GZ1                      # before the value-side decay
                GZ1 = GZ1u * rhov[:, None]
            b = vv[:, None] * kv[None, :]
            Z1post = GZ1 + b
            if DEG2:
                Z2pre = tl.load(z2st_ptr + st2_base + j * PB * N * N
                                + lp[:, None, None] * N * N
                                + offs_n[None, :, None] * N
                                + offs_n[None, None, :])
                M = Z2pre * aa[None, :, :]
                if HAS_W:
                    Mr = tl.sum(M * rv[None, None, :], axis=2)
                    Lam = (M + Mr[:, :, None] * wv[None, None, :]
                           - wv[None, :, None] * Mr[:, None, :])
                else:
                    Lam = M
                Z2post = Lam + 0.5 * (GZ1[:, :, None] * b[:, None, :]
                                      - b[:, :, None] * GZ1[:, None, :])

            # ---- add the per-position output adjoints (post-step values)
            dqtv = tl.load(dqt_ptr + base_n + j * N + offs_n)
            dz1qv = tl.load(dz1q_ptr + base_p + j * P + offs_p)

            dq = tl.zeros([N], dtype=tl.float32)
            dqa = tl.zeros([N], dtype=tl.float32)
            dqb = tl.zeros([N], dtype=tl.float32)
            if pblk == 0:
                dP += qv[:, None] * dqtv[None, :]
                dq += tl.sum(P2 * dqtv[None, :], axis=1)
            dZ1 += dz1qv[:, None] * qv[None, :]
            dq += tl.sum(dz1qv[:, None] * Z1post, axis=0)
            if DEG2:
                qav = tl.load(qa_ptr + base_n + j * N + offs_n)
                qbv = tl.load(qb_ptr + base_n + j * N + offs_n)
                dqtav = tl.load(dqta_ptr + base_n + j * N + offs_n)
                dqtbv = tl.load(dqtb_ptr + base_n + j * N + offs_n)
                dz1qav = tl.load(dz1qa_ptr + base_p + j * P + offs_p)
                dz1qbv = tl.load(dz1qb_ptr + base_p + j * P + offs_p)
                ds2qv = tl.load(ds2q_ptr + base_p + j * P + offs_p)
                if pblk == 0:
                    dP += (qav[:, None] * dqtav[None, :]
                           + qbv[:, None] * dqtbv[None, :])
                    dqa += tl.sum(P2 * dqtav[None, :], axis=1)
                    dqb += tl.sum(P2 * dqtbv[None, :], axis=1)
                dZ1 += (dz1qav[:, None] * qav[None, :]
                        + dz1qbv[:, None] * qbv[None, :])
                dqa += tl.sum(dz1qav[:, None] * Z1post, axis=0)
                dqb += tl.sum(dz1qbv[:, None] * Z1post, axis=0)
                dZ2 += (ds2qv[:, None, None]
                        * (qav[:, None] * qbv[None, :])[None])
                dqa += tl.sum(tl.sum(ds2qv[:, None, None] * Z2post
                                     * qbv[None, None, :], axis=2), axis=0)
                dqb += tl.sum(tl.sum(ds2qv[:, None, None] * Z2post
                                     * qav[None, :, None], axis=1), axis=0)

            # ---- adjoint of the step update
            da = tl.zeros([N], dtype=tl.float32)
            dwv = tl.zeros([N], dtype=tl.float32)
            drv = tl.zeros([N], dtype=tl.float32)

            # Z1' = GZ1 + b ; Z2' = Lam + 0.5 (GZ1 ∧ b)
            dGZ1 = dZ1 + 0.0
            db = dZ1 + 0.0
            if DEG2:
                A2 = 0.5 * (dZ2 - tl.permute(dZ2, (0, 2, 1)))
                dGZ1 += tl.sum(A2 * b[:, None, :], axis=2)
                db += tl.sum(A2 * GZ1[:, :, None], axis=1)
                dLam = dZ2

                # Lam = M + Mr⊗w − w⊗Mr
                if HAS_W:
                    dLt = dLam - tl.permute(dLam, (0, 2, 1))
                    dMr = tl.sum(dLt * wv[None, None, :], axis=2)
                    dwv += tl.sum(tl.sum(dLam * Mr[:, :, None], axis=1), axis=0)
                    dwv -= tl.sum(tl.sum(dLam * Mr[:, None, :], axis=2), axis=0)
                    dM = dLam + dMr[:, :, None] * rv[None, None, :]
                    drv += tl.sum(tl.sum(dMr[:, :, None] * M, axis=1), axis=0)
                else:
                    dM = dLam
                dZ2 = dM * aa[None, :, :]
                t = dM * Z2pre
                da += tl.sum(tl.sum(t * a[None, None, :], axis=2), axis=0)
                da += tl.sum(tl.sum(t * a[None, :, None], axis=1), axis=0)

            # GZ1 = rho ⊙ GZ1u (value-side decay)
            if HAS_RHO:
                tl.store(drho_ptr + base_p + j * P + offs_p,
                         tl.sum(dGZ1 * GZ1u, axis=1))
                dGZ1 = dGZ1 * rhov[:, None]

            # GZ1 = a⊙Z1 + s w
            if HAS_W:
                ds = tl.sum(dGZ1 * wv[None, :], axis=1)
                dwv += tl.sum(dGZ1 * s[:, None], axis=0)
                dG1 = dGZ1 + ds[:, None] * rv[None, :]
                drv += tl.sum(ds[:, None] * G1, axis=0)
            else:
                dG1 = dGZ1
            dZ1 = dG1 * a[None, :]
            da += tl.sum(dG1 * Z1pre, axis=0)

            # b = v ⊗ k
            dvv = tl.sum(db * kv[None, :], axis=1)
            dkv = tl.sum(db * vv[:, None], axis=0)

            # P2 = (I + w rᵀ) diag(a) P     (pblk 0 owns the P chain)
            if pblk == 0:
                if HAS_W:
                    drP = tl.sum(dP * wv[:, None], axis=0)
                    dwv += tl.sum(dP * rP[None, :], axis=1)
                    dP1 = dP + rv[:, None] * drP[None, :]
                    drv += tl.sum(drP[None, :] * P1, axis=1)
                else:
                    dP1 = dP
                dP = dP1 * a[:, None]
                da += tl.sum(dP1 * Ppre, axis=1)

            # ---- write this step's input grads
            tl.store(da_ptr + part + j * N + offs_n, da)
            tl.store(dw_ptr + part + j * N + offs_n, dwv)
            tl.store(dr_ptr + part + j * N + offs_n, drv)
            tl.store(dk_ptr + part + j * N + offs_n, dkv)
            tl.store(dq_ptr + part + j * N + offs_n, dq)
            tl.store(dqa_ptr + part + j * N + offs_n, dqa)
            tl.store(dqb_ptr + part + j * N + offs_n, dqb)
            tl.store(dv_ptr + base_p + j * P + offs_p, dvv)


def phase_a_fused_forward(alpha, w, r, k, v, q, qa, qb, pblk=8, num_warps=4,
                          rho=None):
    """Run the fused Phase A. All inputs [B, NC, C, ·] contiguous fp32 CUDA.

    Returns the same tuple as scan._phase_a_d2:
    (qt, qta, qtb, z1q, z1qa, z1qb, s2q, Pc, Z1c, Z2c)

    rho [B, NC, C, P] (degree-1 only): value-side decay, compiled in via
    HAS_RHO; with rho=None the kernel is the unmodified baseline.
    """
    B, NC, C, N = alpha.shape
    P = v.shape[-1]
    if P % pblk:
        pblk = P
    dev = alpha.device
    has_w = w is not None
    deg2 = qa is not None
    has_rho = rho is not None
    if has_rho and deg2:
        raise NotImplementedError("value-side decay is degree-1 only")
    dummy = alpha  # valid ptr for compiled-out loads/stores

    def ne(*shape):
        return torch.empty(*shape, device=dev)

    qt = ne(B, NC, C, N)
    qta = ne(B, NC, C, N) if deg2 else dummy
    qtb = ne(B, NC, C, N) if deg2 else dummy
    z1q = ne(B, NC, C, P)
    z1qa = ne(B, NC, C, P) if deg2 else dummy
    z1qb = ne(B, NC, C, P) if deg2 else dummy
    s2q = ne(B, NC, C, P) if deg2 else dummy
    Pc = ne(B, NC, N, N)
    Z1c = ne(B, NC, P, N)
    Z2c = ne(B, NC, P, N, N) if deg2 else dummy
    args = [t.contiguous().float() for t in
            (alpha, w if has_w else dummy, r if has_w else dummy, k, v, q,
             qa if deg2 else dummy, qb if deg2 else dummy)]
    _phase_a_kernel[(B * NC, P // pblk)](
        *args, qt, qta, qtb, z1q, z1qa, z1qb, s2q, Pc, Z1c, Z2c,
        dummy, dummy, dummy,                    # dummy state ptrs (STORE=0)
        rho.contiguous().float() if has_rho else dummy,
        NC, P, N=N, C=C, PB=pblk, STORE=0, HAS_W=int(has_w),
        DEG2=int(deg2), HAS_RHO=int(has_rho), num_warps=num_warps)
    if deg2:
        return (qt, qta, qtb, z1q, z1qa, z1qb, s2q, Pc, Z1c, Z2c)
    return (qt, z1q, Pc, Z1c)


FUSED_BACKWARD = True


def phase_a_fused_backward(inputs, grads, has_w=True, deg2=True,
                           pblk=8, num_warps=4):
    """Fused adjoint: replay pass (stores per-step pre-states to scratch),
    then the reverse-loop kernel. Deterministic (per-block partial sums)."""
    has_rho = len(inputs) > 8 and inputs[8] is not None
    alpha, w, r, k, v, q, qa, qb = [t.contiguous().float()
                                    for t in inputs[:8]]
    rho = inputs[8].contiguous().float() if has_rho else alpha
    B, NC, C, N = alpha.shape
    P = v.shape[-1]
    if P % pblk:
        pblk = P
    nblk = P // pblk
    T = B * NC
    dev = alpha.device
    dummy = alpha

    def ne(*shape):
        return torch.empty(*shape, device=dev)

    # replay with state capture
    scratch_n = [ne(B, NC, C, N) for _ in range(3)]
    scratch_p = [ne(B, NC, C, P) for _ in range(4)]
    Pc, Z1c = ne(B, NC, N, N), ne(B, NC, P, N)
    Z2c = ne(B, NC, P, N, N) if deg2 else dummy
    Pst = ne(T, C, N, N)
    Z1st = ne(T * nblk, C, pblk, N)
    Z2st = ne(T * nblk, C, pblk, N, N) if deg2 else dummy
    fwd_args = (alpha, w, r, k, v, q, qa, qb)
    _phase_a_kernel[(T, nblk)](
        *fwd_args, *scratch_n, *scratch_p, Pc, Z1c, Z2c, Pst, Z1st, Z2st,
        rho,
        NC, P, N=N, C=C, PB=pblk, STORE=1, HAS_W=int(has_w),
        DEG2=int(deg2), HAS_RHO=int(has_rho), num_warps=num_warps)

    g = [t.contiguous().float() if t is not None else None for t in grads]
    if deg2:
        # grads order: qt, qta, qtb, z1q, z1qa, z1qb, s2q, Pc, Z1c, Z2c
        def zn():
            return torch.zeros(B, NC, C, N, device=dev)

        def zp():
            return torch.zeros(B, NC, C, P, device=dev)

        dqt, dqta, dqtb = [g[i] if g[i] is not None else zn() for i in range(3)]
        dz1q, dz1qa, dz1qb, ds2q = [
            g[3 + i] if g[3 + i] is not None else zp() for i in range(4)]
        dPc = g[7] if g[7] is not None else torch.zeros(B, NC, N, N, device=dev)
        dZ1c = g[8] if g[8] is not None else torch.zeros(B, NC, P, N, device=dev)
        dZ2c = (g[9] if g[9] is not None
                else torch.zeros(B, NC, P, N, N, device=dev))
    else:
        # grads order: qt, z1q, Pc, Z1c
        dqt = g[0] if g[0] is not None else torch.zeros(B, NC, C, N, device=dev)
        dz1q = g[1] if g[1] is not None else torch.zeros(B, NC, C, P, device=dev)
        dPc = g[2] if g[2] is not None else torch.zeros(B, NC, N, N, device=dev)
        dZ1c = g[3] if g[3] is not None else torch.zeros(B, NC, P, N, device=dev)
        dqta = dqtb = dz1qa = dz1qb = ds2q = dZ2c = dummy

    parts = [torch.empty(nblk, T, C, N, device=dev) for _ in range(7)]
    dv = torch.empty(T, C, P, device=dev)
    drho = torch.empty(T, C, P, device=dev) if has_rho else dummy
    _phase_a_bwd_kernel[(T, nblk)](
        *fwd_args, Pst, Z1st, Z2st,
        dqt, dqta, dqtb, dz1q, dz1qa, dz1qb, ds2q, dPc, dZ1c, dZ2c,
        parts[0], parts[1], parts[2], parts[3], dv,
        parts[4], parts[5], parts[6],
        rho, drho,
        NC, P, N=N, C=C, PB=pblk, HAS_W=int(has_w), DEG2=int(deg2),
        HAS_RHO=int(has_rho), num_warps=num_warps)
    da, dw, dr, dk, dq, dqa, dqb = [
        p.sum(dim=0).view(B, NC, C, N) for p in parts]
    if not has_w:
        dw = dr = None
    if not deg2:
        dqa = dqb = None
    return (da, dw, dr, dk, dv.view(B, NC, C, P), dq, dqa, dqb,
            drho.view(B, NC, C, P) if has_rho else None)


def fused_tiles(deg2):
    """(pblk, num_warps) for the fused Phase A kernels — a pure scheduling
    knob (results identical; tests/test_cloud.py). Degree-2 keeps (8, 4):
    its register footprint scales with PB*N^2. Degree-1 carries only
    PB*N, so the whole value block per program wins: (32, 2) measured 3x
    faster Phase A / -29% train step than (8, 4) on a 2080 Ti (pblk falls
    back to P when P is not a multiple). Re-sweep per card with
    `scripts/bench_d1_cloud.py --sweep-fused`; pin via env
    STEP2_FUSED_PB / STEP2_FUSED_WARPS (read per call, so a sweep can set
    them in-process)."""
    import os
    pb, warps = (8, 4) if deg2 else (32, 2)
    return (int(os.environ.get("STEP2_FUSED_PB", pb)),
            int(os.environ.get("STEP2_FUSED_WARPS", warps)))


class _FusedPhaseA(torch.autograd.Function):
    """Fused forward; backward is the fused adjoint (replay scratch,
    batch-tiled) or eager-recompute when FUSED_BACKWARD is False."""

    @staticmethod
    def forward(ctx, alpha, w, r, k, v, q, qa, qb, rho=None):
        ctx.has_w = w is not None
        ctx.deg2 = qa is not None
        ctx.has_rho = rho is not None
        ctx.save_for_backward(alpha, w if ctx.has_w else alpha,
                              r if ctx.has_w else alpha, k, v, q,
                              qa if ctx.deg2 else alpha,
                              qb if ctx.deg2 else alpha,
                              rho if ctx.has_rho else alpha)
        pblk, warps = fused_tiles(ctx.deg2)
        return phase_a_fused_forward(alpha, w, r, k, v, q, qa, qb,
                                     pblk=pblk, num_warps=warps, rho=rho)

    @staticmethod
    def backward(ctx, *grads):
        if FUSED_BACKWARD:
            # The replay scratch (per-step pre-states) is O(B·L·P·N²); tile
            # the backward over the batch dim to keep it bounded (~1.5 GB),
            # trading one extra kernel launch per tile for memory.
            alpha = ctx.saved_tensors[0]
            B, NC, C, N = alpha.shape
            P = ctx.saved_tensors[4].shape[-1]
            scratch = B * NC * C * P * N * N * 4 * (2 if ctx.deg2 else 1)
            nsplit = max(1, -(-scratch // int(1.5e9)))
            pblk, warps = fused_tiles(ctx.deg2)
            saved = list(ctx.saved_tensors)
            if not ctx.has_rho:
                saved[8] = None
            if nsplit == 1:
                return phase_a_fused_backward(saved, grads,
                                              has_w=ctx.has_w, deg2=ctx.deg2,
                                              pblk=pblk, num_warps=warps)
            step = -(-B // nsplit)
            parts = []
            for i in range(0, B, step):
                sl = slice(i, i + step)
                s_inputs = [None if t is None else t[sl] for t in saved]
                s_grads = [None if g is None else g[sl] for g in grads]
                parts.append(phase_a_fused_backward(
                    s_inputs, s_grads, has_w=ctx.has_w, deg2=ctx.deg2,
                    pblk=pblk, num_warps=warps))
            return tuple(
                None if parts[0][j] is None
                else torch.cat([p[j] for p in parts], dim=0)
                for j in range(9))
        from .scan import _phase_a_d1, _phase_a_d2
        saved = list(ctx.saved_tensors)
        if not ctx.has_w:
            saved[1] = saved[2] = None
        if not ctx.deg2:
            saved[6] = saved[7] = None
        if not ctx.has_rho:
            saved[8] = None
        inputs = [None if t is None else t.detach().requires_grad_(True)
                  for t in saved]
        with torch.enable_grad():
            outs = (_phase_a_d2(*inputs[:8]) if ctx.deg2
                    else _phase_a_d1(*inputs[:6], inputs[8]))
        live = [t for t in inputs if t is not None]
        gs = list(torch.autograd.grad(outs, live, grads, allow_unused=True))
        return tuple(gs.pop(0) if t is not None else None for t in inputs)


def _no_dynamo(fn):
    """torch.compile must not trace into the Triton autograd.Function: mark
    the entry point so dynamo graph-breaks cleanly around it (the cloud
    profile compiles the whole model on either side of this call)."""
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    return disable(fn) if disable is not None else fn


@_no_dynamo
def phase_a_fused(alpha, w, r, k, v, q, qa, qb, rho=None):
    return _FusedPhaseA.apply(alpha, w, r, k, v, q, qa, qb, rho)


def fused_supported(w, r, qa, alpha):
    return (HAS_TRITON and (w is None) == (r is None)
            and alpha.is_cuda and alpha.shape[-1] == 16)
