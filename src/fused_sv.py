"""Fused Triton kernels for Phase A of the Sym²K ⊗ Λ²V chunked scan.

Mirrors src/fused.py. Each program owns one (batch-head × chunk) tile and one
PB×PB block of the value-PAIR grid, carrying its Xi block [PB, PB, N, N] plus
two degree-1 row chains (Z1p for its p-rows, Z1q for its p'-rows) in registers
across the C-step loop. The value-pair axes are inert under the transition, so
pair blocks are fully independent; per-position sv2q and the shared-input
gradients are accumulated through per-block partial buffers summed in torch
(deterministic, no atomics).

Differences from the Λ²K kernel that are easy to get wrong:
- Sym²G(Σ) = M + (Mr)wᵀ + w(Mr)ᵀ + (rᵀMr) wwᵀ — the quadratic term does NOT
  vanish for symmetric M, and it adds VJP paths through rMr in the backward.
- The write ¼(A ∨ k) uses A = (G Z1p) ∧_V v, which couples the two row chains;
  its adjoint feeds BOTH dGZ1p and dGZ1q, and dv splits into p-row and p'-row
  partials.
- z1q/z1q2/Z1c are stored by the qblk == 0 programs (one owner per row block);
  qt/qt2/Pc by the (0, 0) program, as in the Λ²K kernel's pblk == 0.

Scope: key dim N compile-time (16), PB == QB, rank-one or diagonal G.
"""
import torch

from .fused import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _phase_a_sv_kernel(
        alpha_ptr, w_ptr, r_ptr, k_ptr, v_ptr, q_ptr, q2_ptr, bv_ptr,
        qt_ptr, qt2_ptr, z1q_ptr, z1q2_ptr, svp_ptr,
        pc_ptr, z1c_ptr, xic_ptr,
        pst_ptr, z1st_ptr, xist_ptr,
        NC, P,
        N: tl.constexpr, C: tl.constexpr, PB: tl.constexpr,
        NPB: tl.constexpr, STORE: tl.constexpr, HAS_W: tl.constexpr,
    ):
        pid = tl.program_id(0)              # over BH * NC tiles
        pb_lin = tl.program_id(1)           # over NPB*NPB value-pair blocks
        pblk = pb_lin // NPB
        qblk = pb_lin % NPB
        T = tl.num_programs(0)
        offs_n = tl.arange(0, N)
        offs_p = pblk * PB + tl.arange(0, PB)
        offs_q = qblk * PB + tl.arange(0, PB)
        lp = tl.arange(0, PB)

        base_n = pid * C * N
        base_p = pid * C * P
        # scratch bases: Pst [T,C,N,N]; Z1st [T*NPB,C,PB,N] (by qblk==0);
        # Xist [T*NPB*NPB,C,PB,PB,N,N] (own region)
        st1_base = (pid * NPB + pblk) * C * PB * N
        stx_base = (pid * NPB * NPB + pb_lin) * C * PB * PB * N * N
        # sv2q partial buffer [NPB, T, C, P]
        svp_base = (qblk * T + pid) * C * P

        Pm = tl.where(offs_n[:, None] == offs_n[None, :], 1.0, 0.0)
        Z1p = tl.zeros([PB, N], dtype=tl.float32)
        Z1q = tl.zeros([PB, N], dtype=tl.float32)
        Xi = tl.zeros([PB, PB, N, N], dtype=tl.float32)

        for j in range(C):
            if STORE:
                if pb_lin == 0:
                    tl.store(pst_ptr + pid * C * N * N + j * N * N
                             + offs_n[:, None] * N + offs_n[None, :], Pm)
                if qblk == 0:
                    tl.store(z1st_ptr + st1_base + j * PB * N
                             + lp[:, None] * N + offs_n[None, :], Z1p)
                tl.store(xist_ptr + stx_base + j * PB * PB * N * N
                         + lp[:, None, None, None] * PB * N * N
                         + lp[None, :, None, None] * N * N
                         + offs_n[None, None, :, None] * N
                         + offs_n[None, None, None, :], Xi)
            aj = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kj = tl.load(k_ptr + base_n + j * N + offs_n)
            vp = tl.load(v_ptr + base_p + j * P + offs_p)
            vq = tl.load(v_ptr + base_p + j * P + offs_q)

            Pm = Pm * aj[:, None]
            GZ1p = Z1p * aj[None, :]
            GZ1q = Z1q * aj[None, :]
            # Sym²G part 1: M = (a aᵀ) ⊙ Xi
            Xi = Xi * (aj[:, None] * aj[None, :])[None, None, :, :]
            if HAS_W:
                wj = tl.load(w_ptr + base_n + j * N + offs_n)
                rj = tl.load(r_ptr + base_n + j * N + offs_n)
                rP = tl.sum(Pm * rj[:, None], axis=0)
                Pm = Pm + wj[:, None] * rP[None, :]
                sp = tl.sum(GZ1p * rj[None, :], axis=1)
                GZ1p = GZ1p + sp[:, None] * wj[None, :]
                sq = tl.sum(GZ1q * rj[None, :], axis=1)
                GZ1q = GZ1q + sq[:, None] * wj[None, :]
                # Sym²G part 2: + Mr⊗w + w⊗Mr + (rᵀMr) w⊗w
                Mr = tl.sum(Xi * rj[None, None, None, :], axis=3)
                rMr = tl.sum(Mr * rj[None, None, :], axis=2)
                Xi = (Xi + Mr[:, :, :, None] * wj[None, None, None, :]
                      + wj[None, None, :, None] * Mr[:, :, None, :]
                      + rMr[:, :, None, None]
                      * (wj[:, None] * wj[None, :])[None, None, :, :])
            # write: ¼ (A ∨ k), A = (G Z1p) ∧_V v
            A = (GZ1p[:, None, :] * vq[None, :, None]
                 - vp[:, None, None] * GZ1q[None, :, :])
            T1 = A[:, :, :, None] * kj[None, None, None, :]
            Xi = Xi + 0.25 * (T1 + tl.permute(T1, (0, 1, 3, 2)))
            Z1p = GZ1p + vp[:, None] * kj[None, :]
            Z1q = GZ1q + vq[:, None] * kj[None, :]

            # per-position outputs
            qj = tl.load(q_ptr + base_n + j * N + offs_n)
            q2j = tl.load(q2_ptr + base_n + j * N + offs_n)
            bvq = tl.load(bv_ptr + base_p + j * P + offs_q)
            if pb_lin == 0:
                tl.store(qt_ptr + base_n + j * N + offs_n,
                         tl.sum(Pm * qj[:, None], axis=0))
                tl.store(qt2_ptr + base_n + j * N + offs_n,
                         tl.sum(Pm * q2j[:, None], axis=0))
            if qblk == 0:
                tl.store(z1q_ptr + base_p + j * P + offs_p,
                         tl.sum(Z1p * qj[None, :], axis=1))
                tl.store(z1q2_ptr + base_p + j * P + offs_p,
                         tl.sum(Z1p * q2j[None, :], axis=1))
            S = tl.sum(tl.sum(Xi * q2j[None, None, :, None], axis=2)
                       * q2j[None, None, :], axis=2)
            tl.store(svp_ptr + svp_base + j * P + offs_p,
                     tl.sum(S * bvq[None, :], axis=1))

        # chunk-boundary summaries
        if pb_lin == 0:
            tl.store(pc_ptr + pid * N * N
                     + offs_n[:, None] * N + offs_n[None, :], Pm)
        if qblk == 0:
            tl.store(z1c_ptr + pid * P * N
                     + offs_p[:, None] * N + offs_n[None, :], Z1p)
        tl.store(xic_ptr + pid * P * P * N * N
                 + offs_p[:, None, None, None] * P * N * N
                 + offs_q[None, :, None, None] * N * N
                 + offs_n[None, None, :, None] * N
                 + offs_n[None, None, None, :], Xi)


    @triton.jit
    def _phase_a_sv_bwd_kernel(
        alpha_ptr, w_ptr, r_ptr, k_ptr, v_ptr, q_ptr, q2_ptr, bv_ptr,
        pst_ptr, z1st_ptr, xist_ptr,
        dqt_ptr, dqt2_ptr, dz1q_ptr, dz1q2_ptr, dsv_ptr,
        dpc_ptr, dz1c_ptr, dxic_ptr,
        da_ptr, dw_ptr, dr_ptr, dk_ptr, dq_ptr, dq2_ptr,
        dvp_ptr, dvq_ptr, dbv_ptr,
        NC, P,
        N: tl.constexpr, C: tl.constexpr, PB: tl.constexpr,
        NPB: tl.constexpr, HAS_W: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pb_lin = tl.program_id(1)
        pblk = pb_lin // NPB
        qblk = pb_lin % NPB
        T = tl.num_programs(0)
        offs_n = tl.arange(0, N)
        offs_p = pblk * PB + tl.arange(0, PB)
        offs_q = qblk * PB + tl.arange(0, PB)
        lp = tl.arange(0, PB)
        base_n = pid * C * N
        base_p = pid * C * P
        st1p_base = (pid * NPB + pblk) * C * PB * N
        st1q_base = (pid * NPB + qblk) * C * PB * N
        stx_base = (pid * NPB * NPB + pb_lin) * C * PB * PB * N * N
        # partial-buffer bases: [NBLKS, T, C, N] for shared n-vectors;
        # [NPB, T, C, P] for dvp (by qblk) / dvq, dbv (by pblk)
        part_n = (pb_lin * T + pid) * C * N
        part_vp = (qblk * T + pid) * C * P
        part_vq = (pblk * T + pid) * C * P

        # carried adjoints from the chunk-summary grads
        dP = tl.load(dpc_ptr + pid * N * N
                     + offs_n[:, None] * N + offs_n[None, :])
        dZ1p = tl.zeros([PB, N], dtype=tl.float32)
        if qblk == 0:
            dZ1p += tl.load(dz1c_ptr + pid * P * N
                            + offs_p[:, None] * N + offs_n[None, :])
        dZ1q = tl.zeros([PB, N], dtype=tl.float32)
        dXi = tl.load(dxic_ptr + pid * P * P * N * N
                      + offs_p[:, None, None, None] * P * N * N
                      + offs_q[None, :, None, None] * N * N
                      + offs_n[None, None, :, None] * N
                      + offs_n[None, None, None, :])

        for jj in range(C):
            j = C - 1 - jj
            a = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kv = tl.load(k_ptr + base_n + j * N + offs_n)
            vp = tl.load(v_ptr + base_p + j * P + offs_p)
            vq = tl.load(v_ptr + base_p + j * P + offs_q)
            qv = tl.load(q_ptr + base_n + j * N + offs_n)
            q2v = tl.load(q2_ptr + base_n + j * N + offs_n)
            bvq = tl.load(bv_ptr + base_p + j * P + offs_q)

            # ---- recompute the forward step from stored pre-states
            Ppre = tl.load(pst_ptr + pid * C * N * N + j * N * N
                           + offs_n[:, None] * N + offs_n[None, :])
            Z1p_pre = tl.load(z1st_ptr + st1p_base + j * PB * N
                              + lp[:, None] * N + offs_n[None, :])
            Z1q_pre = tl.load(z1st_ptr + st1q_base + j * PB * N
                              + lp[:, None] * N + offs_n[None, :])
            Xi_pre = tl.load(xist_ptr + stx_base + j * PB * PB * N * N
                             + lp[:, None, None, None] * PB * N * N
                             + lp[None, :, None, None] * N * N
                             + offs_n[None, None, :, None] * N
                             + offs_n[None, None, None, :])
            P1 = Ppre * a[:, None]
            G1p = Z1p_pre * a[None, :]
            G1q = Z1q_pre * a[None, :]
            aa = a[:, None] * a[None, :]
            M = Xi_pre * aa[None, None, :, :]
            if HAS_W:
                wv = tl.load(w_ptr + base_n + j * N + offs_n)
                rv = tl.load(r_ptr + base_n + j * N + offs_n)
                rP = tl.sum(P1 * rv[:, None], axis=0)
                P2 = P1 + wv[:, None] * rP[None, :]
                sp = tl.sum(G1p * rv[None, :], axis=1)
                GZ1p = G1p + sp[:, None] * wv[None, :]
                sq = tl.sum(G1q * rv[None, :], axis=1)
                GZ1q = G1q + sq[:, None] * wv[None, :]
                Mr = tl.sum(M * rv[None, None, None, :], axis=3)
                rMr = tl.sum(Mr * rv[None, None, :], axis=2)
                Lam = (M + Mr[:, :, :, None] * wv[None, None, None, :]
                       + wv[None, None, :, None] * Mr[:, :, None, :]
                       + rMr[:, :, None, None]
                       * (wv[:, None] * wv[None, :])[None, None, :, :])
            else:
                P2 = P1
                GZ1p = G1p
                GZ1q = G1q
                Lam = M
            A = (GZ1p[:, None, :] * vq[None, :, None]
                 - vp[:, None, None] * GZ1q[None, :, :])
            T1 = A[:, :, :, None] * kv[None, None, None, :]
            Xi_post = Lam + 0.25 * (T1 + tl.permute(T1, (0, 1, 3, 2)))
            Z1p_post = GZ1p + vp[:, None] * kv[None, :]

            # ---- inject per-position output adjoints (post-step values)
            dq = tl.zeros([N], dtype=tl.float32)
            dq2 = tl.zeros([N], dtype=tl.float32)
            if pb_lin == 0:
                dqtv = tl.load(dqt_ptr + base_n + j * N + offs_n)
                dqt2v = tl.load(dqt2_ptr + base_n + j * N + offs_n)
                dP += qv[:, None] * dqtv[None, :] + q2v[:, None] * dqt2v[None, :]
                dq += tl.sum(P2 * dqtv[None, :], axis=1)
                dq2 += tl.sum(P2 * dqt2v[None, :], axis=1)
            if qblk == 0:
                dz1qv = tl.load(dz1q_ptr + base_p + j * P + offs_p)
                dz1q2v = tl.load(dz1q2_ptr + base_p + j * P + offs_p)
                dZ1p += (dz1qv[:, None] * qv[None, :]
                         + dz1q2v[:, None] * q2v[None, :])
                dq += tl.sum(dz1qv[:, None] * Z1p_post, axis=0)
                dq2 += tl.sum(dz1q2v[:, None] * Z1p_post, axis=0)
            # sv2q: S = q2ᵀ Xi_post q2 blockwise, out_p = Σ_q S bv_q
            dsvv = tl.load(dsv_ptr + base_p + j * P + offs_p)
            dS = dsvv[:, None] * bvq[None, :]
            Xq = tl.sum(Xi_post * q2v[None, None, None, :], axis=3)
            XqT = tl.sum(Xi_post * q2v[None, None, :, None], axis=2)
            Sblk = tl.sum(Xq * q2v[None, None, :], axis=2)
            tl.store(dbv_ptr + part_vq + j * P + offs_q,
                     tl.sum(dsvv[:, None] * Sblk, axis=0))
            dq2 += tl.sum(tl.sum(dS[:, :, None] * (Xq + XqT), axis=1), axis=0)
            dXi += dS[:, :, None, None] * (q2v[:, None] * q2v[None, :])[None, None, :, :]

            # ---- step adjoints (reverse of the forward order)
            da = tl.zeros([N], dtype=tl.float32)
            dwv = tl.zeros([N], dtype=tl.float32)
            drv = tl.zeros([N], dtype=tl.float32)

            # Z1p' = GZ1p + vp⊗k ; Z1q' = GZ1q + vq⊗k
            dGZ1p = dZ1p + 0.0
            dGZ1q = dZ1q + 0.0
            dvpv = tl.sum(dZ1p * kv[None, :], axis=1)
            dvqv = tl.sum(dZ1q * kv[None, :], axis=1)
            dkv = (tl.sum(dZ1p * vp[:, None], axis=0)
                   + tl.sum(dZ1q * vq[:, None], axis=0))

            # Xi' = Lam + 0.25 (T1 + T1ᵀ),  T1 = A ⊗ k
            dsym = 0.25 * (dXi + tl.permute(dXi, (0, 1, 3, 2)))
            dA = tl.sum(dsym * kv[None, None, None, :], axis=3)
            dkv += tl.sum(tl.sum(tl.sum(dsym * A[:, :, :, None], axis=2),
                                 axis=1), axis=0)
            # A = GZ1p ∧_V v  (couples both chains)
            dGZ1p += tl.sum(dA * vq[None, :, None], axis=1)
            dvqv += tl.sum(tl.sum(dA * GZ1p[:, None, :], axis=2), axis=0)
            dvpv += -tl.sum(tl.sum(dA * GZ1q[None, :, :], axis=2), axis=1)
            dGZ1q += -tl.sum(dA * vp[:, None, None], axis=0)
            dLam = dXi

            # Lam = M + Mr⊗w + w⊗Mr + (rᵀMr) w⊗w
            if HAS_W:
                dLs = dLam + tl.permute(dLam, (0, 1, 3, 2))
                dMr = tl.sum(dLs * wv[None, None, None, :], axis=3)
                dwv += tl.sum(tl.sum(tl.sum(dLs * Mr[:, :, :, None], axis=2),
                                     axis=1), axis=0)
                dLsw = tl.sum(dLs * wv[None, None, None, :], axis=3)
                dwv += tl.sum(tl.sum(rMr[:, :, None] * dLsw, axis=1), axis=0)
                wLamw = tl.sum(tl.sum(
                    dLam * wv[None, None, :, None], axis=2)
                    * wv[None, None, :], axis=2)              # drMr
                dMr += wLamw[:, :, None] * rv[None, None, :]
                drv += tl.sum(tl.sum(wLamw[:, :, None] * Mr, axis=1), axis=0)
                dM = dLam + dMr[:, :, :, None] * rv[None, None, None, :]
                drv += tl.sum(tl.sum(tl.sum(dMr[:, :, :, None] * M, axis=2),
                                     axis=1), axis=0)
            else:
                dM = dLam
            dXi = dM * aa[None, None, :, :]
            t4 = dM * Xi_pre
            da += tl.sum(tl.sum(tl.sum(t4 * a[None, None, None, :], axis=3),
                                axis=1), axis=0)
            da += tl.sum(tl.sum(tl.sum(t4 * a[None, None, :, None], axis=2),
                                axis=1), axis=0)

            # GZ1 = a⊙Z1 + s w   (both chains)
            if HAS_W:
                dsp = tl.sum(dGZ1p * wv[None, :], axis=1)
                dwv += tl.sum(dGZ1p * sp[:, None], axis=0)
                dG1p = dGZ1p + dsp[:, None] * rv[None, :]
                drv += tl.sum(dsp[:, None] * G1p, axis=0)
                dsq = tl.sum(dGZ1q * wv[None, :], axis=1)
                dwv += tl.sum(dGZ1q * sq[:, None], axis=0)
                dG1q = dGZ1q + dsq[:, None] * rv[None, :]
                drv += tl.sum(dsq[:, None] * G1q, axis=0)
            else:
                dG1p = dGZ1p
                dG1q = dGZ1q
            dZ1p = dG1p * a[None, :]
            da += tl.sum(dG1p * Z1p_pre, axis=0)
            dZ1q = dG1q * a[None, :]
            da += tl.sum(dG1q * Z1q_pre, axis=0)

            # P2 = (I + w rᵀ) diag(a) P    (the (0,0) program owns the chain)
            if pb_lin == 0:
                if HAS_W:
                    drP = tl.sum(dP * wv[:, None], axis=0)
                    dwv += tl.sum(dP * rP[None, :], axis=1)
                    dP1 = dP + rv[:, None] * drP[None, :]
                    drv += tl.sum(drP[None, :] * P1, axis=1)
                else:
                    dP1 = dP
                dP = dP1 * a[:, None]
                da += tl.sum(dP1 * Ppre, axis=1)

            # ---- write this step's input-grad partials
            tl.store(da_ptr + part_n + j * N + offs_n, da)
            tl.store(dw_ptr + part_n + j * N + offs_n, dwv)
            tl.store(dr_ptr + part_n + j * N + offs_n, drv)
            tl.store(dk_ptr + part_n + j * N + offs_n, dkv)
            tl.store(dq_ptr + part_n + j * N + offs_n, dq)
            tl.store(dq2_ptr + part_n + j * N + offs_n, dq2)
            tl.store(dvp_ptr + part_vp + j * P + offs_p, dvpv)
            tl.store(dvq_ptr + part_vq + j * P + offs_q, dvqv)


def phase_a_sv_fused_forward(alpha, w, r, k, v, q, q2, bv, pb=4, num_warps=4):
    """Fused Phase A for the sym2k channel. Inputs [B, NC, C, ·] fp32 CUDA.

    Returns the same tuple as scan_sv._phase_a_sv:
    (qt, qt2, z1q, z1q2, sv2q, Pc, Z1c, Xi2c) with Xi2c [B, NC, P·P, N, N].
    """
    B, NC, C, N = alpha.shape
    P = v.shape[-1]
    while P % pb:
        pb //= 2
    npb = P // pb
    T = B * NC
    dev = alpha.device
    has_w = w is not None
    dummy = alpha

    def ne(*s):
        return torch.empty(*s, device=dev)

    qt, qt2 = ne(B, NC, C, N), ne(B, NC, C, N)
    z1q, z1q2 = ne(B, NC, C, P), ne(B, NC, C, P)
    svp = ne(npb, T, C, P)
    Pc, Z1c = ne(B, NC, N, N), ne(B, NC, P, N)
    Xic = ne(B, NC, P, P, N, N)
    args = [t.contiguous().float() for t in
            (alpha, w if has_w else dummy, r if has_w else dummy,
             k, v, q, q2, bv)]
    _phase_a_sv_kernel[(T, npb * npb)](
        *args, qt, qt2, z1q, z1q2, svp, Pc, Z1c, Xic,
        dummy, dummy, dummy,
        NC, P, N=N, C=C, PB=pb, NPB=npb, STORE=0, HAS_W=int(has_w),
        num_warps=num_warps)
    sv2q = svp.sum(dim=0).view(B, NC, C, P)
    return qt, qt2, z1q, z1q2, sv2q, Pc, Z1c, Xic.view(B, NC, P * P, N, N)


def phase_a_sv_fused_backward(inputs, grads, has_w=True, pb=2, num_warps=4):
    """Fused adjoint: replay pass storing per-step pre-states to scratch,
    then the reverse-loop kernel. Deterministic (per-block partial sums).

    pb defaults smaller than the forward's: the reverse step keeps ~6 live
    rank-4 blocks (dXi, Xi_pre, M, Lam/Xi_post, dsym, dM) in registers.
    """
    alpha, w, r, k, v, q, q2, bv = [t.contiguous().float() for t in inputs]
    B, NC, C, N = alpha.shape
    P = v.shape[-1]
    while P % pb:
        pb //= 2
    npb = P // pb
    nblks = npb * npb
    T = B * NC
    dev = alpha.device
    dummy = alpha

    def ne(*s):
        return torch.empty(*s, device=dev)

    # replay with state capture
    o_qt, o_qt2 = ne(B, NC, C, N), ne(B, NC, C, N)
    o_z1q, o_z1q2 = ne(B, NC, C, P), ne(B, NC, C, P)
    o_svp = ne(npb, T, C, P)
    Pc, Z1c, Xic = ne(B, NC, N, N), ne(B, NC, P, N), ne(B, NC, P, P, N, N)
    Pst = ne(T, C, N, N)
    Z1st = ne(T * npb, C, pb, N)
    Xist = ne(T * nblks, C, pb, pb, N, N)
    fwd_args = (alpha, w if has_w else dummy, r if has_w else dummy,
                k, v, q, q2, bv)
    _phase_a_sv_kernel[(T, nblks)](
        *fwd_args, o_qt, o_qt2, o_z1q, o_z1q2, o_svp, Pc, Z1c, Xic,
        Pst, Z1st, Xist,
        NC, P, N=N, C=C, PB=pb, NPB=npb, STORE=1, HAS_W=int(has_w),
        num_warps=num_warps)

    g = [t.contiguous().float() if t is not None else None for t in grads]

    def zn():
        return torch.zeros(B, NC, C, N, device=dev)

    def zp():
        return torch.zeros(B, NC, C, P, device=dev)

    dqt = g[0] if g[0] is not None else zn()
    dqt2 = g[1] if g[1] is not None else zn()
    dz1q = g[2] if g[2] is not None else zp()
    dz1q2 = g[3] if g[3] is not None else zp()
    dsv = g[4] if g[4] is not None else zp()
    dPc = g[5] if g[5] is not None else torch.zeros(B, NC, N, N, device=dev)
    dZ1c = g[6] if g[6] is not None else torch.zeros(B, NC, P, N, device=dev)
    dXic = (g[7] if g[7] is not None
            else torch.zeros(B, NC, P * P, N, N, device=dev))

    parts_n = [ne(nblks, T, C, N) for _ in range(6)]
    dvp_part, dvq_part, dbv_part = [ne(npb, T, C, P) for _ in range(3)]
    _phase_a_sv_bwd_kernel[(T, nblks)](
        *fwd_args, Pst, Z1st, Xist,
        dqt, dqt2, dz1q, dz1q2, dsv, dPc, dZ1c, dXic,
        *parts_n, dvp_part, dvq_part, dbv_part,
        NC, P, N=N, C=C, PB=pb, NPB=npb, HAS_W=int(has_w),
        num_warps=num_warps)
    da, dw, dr, dk, dq, dq2 = [
        p.sum(dim=0).view(B, NC, C, N) for p in parts_n]
    dv = (dvp_part.sum(dim=0) + dvq_part.sum(dim=0)).view(B, NC, C, P)
    dbv = dbv_part.sum(dim=0).view(B, NC, C, P)
    if not has_w:
        dw = dr = None
    return da, dw, dr, dk, dv, dq, dq2, dbv


FUSED_SV_BACKWARD = True


class _FusedPhaseASV(torch.autograd.Function):
    """Fused forward; backward is either the fused adjoint (replay scratch,
    batch-tiled) or eager-recompute through scan_sv._phase_a_sv."""

    @staticmethod
    def forward(ctx, alpha, w, r, k, v, q, q2, bv):
        ctx.has_w = w is not None
        ctx.save_for_backward(alpha, w if ctx.has_w else alpha,
                              r if ctx.has_w else alpha, k, v, q, q2, bv)
        return phase_a_sv_fused_forward(alpha, w, r, k, v, q, q2, bv)

    @staticmethod
    def backward(ctx, *grads):
        if FUSED_SV_BACKWARD:
            alpha = ctx.saved_tensors[0]
            B, NC, C, N = alpha.shape
            P = ctx.saved_tensors[4].shape[-1]
            # replay scratch is dominated by per-step Xi pre-states:
            # T · C · P² · N² floats
            scratch = B * NC * C * P * P * N * N * 4
            nsplit = max(1, -(-scratch // int(1.5e9)))
            if nsplit == 1:
                return phase_a_sv_fused_backward(ctx.saved_tensors, grads,
                                                 has_w=ctx.has_w)
            step = -(-B // nsplit)
            parts = []
            for i in range(0, B, step):
                sl = slice(i, i + step)
                s_inputs = [t[sl] for t in ctx.saved_tensors]
                s_grads = [None if g is None else g[sl] for g in grads]
                parts.append(phase_a_sv_fused_backward(s_inputs, s_grads,
                                                       has_w=ctx.has_w))
            return tuple(
                None if parts[0][j] is None
                else torch.cat([p[j] for p in parts], dim=0)
                for j in range(8))
        from .scan_sv import _phase_a_sv
        saved = list(ctx.saved_tensors)
        if not ctx.has_w:
            saved[1] = saved[2] = None
        inputs = [None if t is None else t.detach().requires_grad_(True)
                  for t in saved]
        with torch.enable_grad():
            outs = _phase_a_sv(*inputs)
        live = [t for t in inputs if t is not None]
        gs = list(torch.autograd.grad(outs, live, grads, allow_unused=True))
        return tuple(gs.pop(0) if t is not None else None for t in inputs)


def phase_a_sv_fused(alpha, w, r, k, v, q, q2, bv):
    return _FusedPhaseASV.apply(alpha, w, r, k, v, q, q2, bv)


def fused_sv_supported(w, r, alpha):
    return (HAS_TRITON and (w is None) == (r is None)
            and alpha.is_cuda and alpha.shape[-1] == 16)
