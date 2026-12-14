"""Fused Triton kernels for Phase A of the overwrite-residue chunked scan.

Two-kernel split (v2): the transported-key/prefix machinery (P chain, keys
chain, probe, φ, λ, qt/qt2 pullbacks) lives in a small per-(lane×chunk)
kernel; the pair-block kernel carries ONLY what the Ξ update needs
(Z1p/Z1q chains + the [PB,PB,N,N] Ξ tile, λ loaded precomputed). The v1
single-kernel design replicated the O(C·N) keys chain across all NPB² pair
programs — ~65k redundant ops per token per program against a ~1k-element Ξ
update — measured 3.5x slower than the sym2k kernel at equal dims.

The write is λ (u∧v) ⊗ k^{⊗2} with u = (Z1 ⊙ α) · k on the *pre-write*
state — not pair_cross and not ¼(A∨k).

Backward: replay both kernels with STORE=1 (keys kernel spills Pm/keys
history; pair kernel spills Z1p/Ξ pre-states), run the pair-block adjoint
(which also emits per-block dλ partials), then the keys adjoint (single
owner per lane×chunk — direct stores, no partial buffers) consuming the
summed dλ. T = Σ_s λ_s v_s ⊗ kend_s^{⊗2} ⊗ probe_s stays a torch einsum
with a hand-written VJP, s-sliced to bound the rank-6 intermediate.

Scope: key dim N compile-time (16), PB == QB, rank-one or diagonal G.
"""
import os

import torch

from .fused import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _keys_ow_kernel(
        alpha_ptr, w_ptr, r_ptr, k_ptr, q_ptr, q2_ptr,
        qt_ptr, qt2_ptr, probe_ptr, lam_ptr, phi_ptr, kend_ptr, pc_ptr,
        pst_ptr, keyst_ptr,
        NC,
        N: tl.constexpr, C: tl.constexpr, STORE: tl.constexpr,
        HAS_W: tl.constexpr, ONES: tl.constexpr, SNAP: tl.constexpr,
        NG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = tl.arange(0, N)
        offs_c = tl.arange(0, C)
        base_n = pid * C * N

        Pm = tl.where(offs_n[:, None] == offs_n[None, :], 1.0, 0.0)
        keys = tl.zeros([C, N], dtype=tl.float32)

        for j in range(C):
            if STORE:
                tl.store(pst_ptr + pid * C * N * N + j * N * N
                         + offs_n[:, None] * N + offs_n[None, :], Pm)
                if j % SNAP == 0:
                    tl.store(keyst_ptr + pid.to(tl.int64) * NG * C * N
                             + (j // SNAP) * C * N
                             + offs_c[:, None] * N + offs_n[None, :], keys)
            aj = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kj = tl.load(k_ptr + base_n + j * N + offs_n)
            ak = aj * kj

            # exclusive probe *before* P ← G P. STORE=1 is the backward
            # replay: only checkpoints are consumed, so skip outputs.
            if not STORE:
                tl.store(probe_ptr + base_n + j * N + offs_n,
                         tl.sum(Pm * ak[:, None], axis=0))
                if ONES:
                    lam = 1.0
                else:
                    if HAS_W:
                        wj = tl.load(w_ptr + base_n + j * N + offs_n)
                        rj = tl.load(r_ptr + base_n + j * N + offs_n)
                        lam = (-tl.sum(wj * kj)) * tl.sum(rj * kj)
                    else:
                        lam = 0.0
                tl.store(lam_ptr + pid * C + j, lam)

            Pm = Pm * aj[:, None]
            keys = keys * aj[None, :]
            if HAS_W:
                wj = tl.load(w_ptr + base_n + j * N + offs_n)
                rj = tl.load(r_ptr + base_n + j * N + offs_n)
                rP = tl.sum(Pm * rj[:, None], axis=0)
                Pm = Pm + wj[:, None] * rP[None, :]
                ks = tl.sum(keys * rj[None, :], axis=1)
                keys = keys + ks[:, None] * wj[None, :]
            slot = offs_c == j
            keys = tl.where(slot[:, None], kj[None, :], keys)

            if not STORE:
                qj = tl.load(q_ptr + base_n + j * N + offs_n)
                q2j = tl.load(q2_ptr + base_n + j * N + offs_n)
                tl.store(phi_ptr + pid * C * C + j * C + offs_c,
                         tl.sum(keys * q2j[None, :], axis=1))
                tl.store(qt_ptr + base_n + j * N + offs_n,
                         tl.sum(Pm * qj[:, None], axis=0))
                tl.store(qt2_ptr + base_n + j * N + offs_n,
                         tl.sum(Pm * q2j[:, None], axis=0))

        if not STORE:
            tl.store(pc_ptr + pid * N * N
                     + offs_n[:, None] * N + offs_n[None, :], Pm)
            tl.store(kend_ptr + base_n
                     + offs_c[:, None] * N + offs_n[None, :], keys)


    @triton.jit
    def _phase_a_ow_kernel(
        alpha_ptr, w_ptr, r_ptr, k_ptr, v_ptr, q_ptr, q2_ptr, lam_ptr,
        z1q_ptr, bloc_ptr, z1c_ptr, xic_ptr,
        z1st_ptr, xist_ptr,
        NC, P,
        N: tl.constexpr, C: tl.constexpr, PB: tl.constexpr,
        NPB: tl.constexpr, STORE: tl.constexpr, HAS_W: tl.constexpr,
        SNAP: tl.constexpr, NG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pblk = tl.program_id(1)
        qblk = tl.program_id(2)
        if pblk < qblk:
            return
        pb_lin = pblk * (pblk + 1) // 2 + qblk
        offs_n = tl.arange(0, N)
        offs_p = pblk * PB + tl.arange(0, PB)
        offs_q = qblk * PB + tl.arange(0, PB)
        lp = tl.arange(0, PB)

        base_n = pid * C * N
        base_p = pid * C * P
        st1_base = (pid * NPB + pblk) * C * PB * N
        pid64 = pid.to(tl.int64)
        stx_base = ((pid64 * (NPB * (NPB + 1) // 2) + pb_lin)
                    * NG * PB * PB * N * N)

        Z1p = tl.zeros([PB, N], dtype=tl.float32)
        Z1q = tl.zeros([PB, N], dtype=tl.float32)
        Xi = tl.zeros([PB, PB, N, N], dtype=tl.float32)

        for j in range(C):
            if STORE:
                if qblk == 0:
                    tl.store(z1st_ptr + st1_base + j * PB * N
                             + lp[:, None] * N + offs_n[None, :], Z1p)
                if j % SNAP == 0:
                    tl.store(xist_ptr + stx_base + (j // SNAP) * PB * PB * N * N
                             + lp[:, None, None, None] * PB * N * N
                             + lp[None, :, None, None] * N * N
                             + offs_n[None, None, :, None] * N
                             + offs_n[None, None, None, :], Xi)
            aj = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kj = tl.load(k_ptr + base_n + j * N + offs_n)
            vp = tl.load(v_ptr + base_p + j * P + offs_p)
            vq = tl.load(v_ptr + base_p + j * P + offs_q)
            ak = aj * kj
            lam = tl.load(lam_ptr + pid * C + j)

            # u = (Z1 ⊙ α) · k on the pre-write, pre-G state
            up = tl.sum(Z1p * ak[None, :], axis=1)
            uq = tl.sum(Z1q * ak[None, :], axis=1)

            GZ1p = Z1p * aj[None, :]
            GZ1q = Z1q * aj[None, :]
            Xi = Xi * (aj[:, None] * aj[None, :])[None, None, :, :]
            if HAS_W:
                wj = tl.load(w_ptr + base_n + j * N + offs_n)
                rj = tl.load(r_ptr + base_n + j * N + offs_n)
                sp = tl.sum(GZ1p * rj[None, :], axis=1)
                GZ1p = GZ1p + sp[:, None] * wj[None, :]
                sq = tl.sum(GZ1q * rj[None, :], axis=1)
                GZ1q = GZ1q + sq[:, None] * wj[None, :]
                Mr = tl.sum(Xi * rj[None, None, None, :], axis=3)
                rMr = tl.sum(Mr * rj[None, None, :], axis=2)
                Xi = (Xi + Mr[:, :, :, None] * wj[None, None, None, :]
                      + wj[None, None, :, None] * Mr[:, :, None, :]
                      + rMr[:, :, None, None]
                      * (wj[:, None] * wj[None, :])[None, None, :, :])

            # write: λ (u∧v) ⊗ kkᵀ   (no ¼)
            W = up[:, None] * vq[None, :] - vp[:, None] * uq[None, :]
            kk = kj[:, None] * kj[None, :]
            Xi = Xi + lam * W[:, :, None, None] * kk[None, None, :, :]
            Z1p = GZ1p + vp[:, None] * kj[None, :]
            Z1q = GZ1q + vq[:, None] * kj[None, :]

            if not STORE:
                if qblk == 0:
                    qj = tl.load(q_ptr + base_n + j * N + offs_n)
                    tl.store(z1q_ptr + base_p + j * P + offs_p,
                             tl.sum(Z1p * qj[None, :], axis=1))
                q2j = tl.load(q2_ptr + base_n + j * N + offs_n)
                S = tl.sum(tl.sum(Xi * q2j[None, None, :, None], axis=2)
                           * q2j[None, None, :], axis=2)
                tl.store(bloc_ptr + pid * C * P * P + j * P * P
                         + offs_p[:, None] * P + offs_q[None, :], S)
                if pblk != qblk:
                    tl.store(bloc_ptr + pid * C * P * P + j * P * P
                             + offs_q[:, None] * P + offs_p[None, :],
                             -tl.permute(S, (1, 0)))

        if not STORE:
            if qblk == 0:
                tl.store(z1c_ptr + pid * P * N
                         + offs_p[:, None] * N + offs_n[None, :], Z1p)
            tl.store(xic_ptr + pid * P * P * N * N
                     + offs_p[:, None, None, None] * P * N * N
                     + offs_q[None, :, None, None] * N * N
                     + offs_n[None, None, :, None] * N
                     + offs_n[None, None, None, :], Xi)
            if pblk != qblk:
                tl.store(xic_ptr + pid * P * P * N * N
                         + offs_q[:, None, None, None] * P * N * N
                         + offs_p[None, :, None, None] * N * N
                         + offs_n[None, None, :, None] * N
                         + offs_n[None, None, None, :],
                         -tl.permute(Xi, (1, 0, 2, 3)))


    @triton.jit
    def _keys_ow_bwd_kernel(
        alpha_ptr, w_ptr, r_ptr, k_ptr, q_ptr, q2_ptr,
        pst_ptr, keyst_ptr,
        dqt_ptr, dqt2_ptr, dprobe_ptr, dlam_ptr, dphi_ptr, dkend_ptr,
        dpc_ptr,
        da_ptr, dw_ptr, dr_ptr, dk_ptr, dq_ptr, dq2_ptr,
        gkbuf_ptr,
        NC,
        N: tl.constexpr, C: tl.constexpr, HAS_W: tl.constexpr,
        ONES: tl.constexpr, SNAP: tl.constexpr, NG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = tl.arange(0, N)
        offs_c = tl.arange(0, C)
        base_n = pid * C * N

        dP = tl.load(dpc_ptr + pid * N * N
                     + offs_n[:, None] * N + offs_n[None, :])
        dkeys = tl.load(dkend_ptr + base_n
                        + offs_c[:, None] * N + offs_n[None, :])

        for gg in range(NG):
          g = NG - 1 - gg
          j0 = g * SNAP
          krun = tl.load(keyst_ptr + pid.to(tl.int64) * NG * C * N
                         + g * C * N
                         + offs_c[:, None] * N + offs_n[None, :])
          # advance SNAP-1 times; the last snapshot needs no advance
          # (SNAP=1 degenerates to the tail store: per-token storage)
          for jf_off in range(SNAP - 1):
              jf = j0 + jf_off
              tl.store(gkbuf_ptr + pid * SNAP * C * N + jf_off * C * N
                       + offs_c[:, None] * N + offs_n[None, :], krun)
              af = tl.load(alpha_ptr + base_n + jf * N + offs_n)
              kf = tl.load(k_ptr + base_n + jf * N + offs_n)
              krun = krun * af[None, :]
              if HAS_W:
                  wf = tl.load(w_ptr + base_n + jf * N + offs_n)
                  rf = tl.load(r_ptr + base_n + jf * N + offs_n)
                  kks = tl.sum(krun * rf[None, :], axis=1)
                  krun = krun + kks[:, None] * wf[None, :]
              slotf = offs_c == jf
              krun = tl.where(slotf[:, None], kf[None, :], krun)
          tl.store(gkbuf_ptr + pid * SNAP * C * N + (SNAP - 1) * C * N
                   + offs_c[:, None] * N + offs_n[None, :], krun)
          for jj in range(SNAP):
            j = j0 + SNAP - 1 - jj
            a = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kv = tl.load(k_ptr + base_n + j * N + offs_n)
            qv = tl.load(q_ptr + base_n + j * N + offs_n)
            q2v = tl.load(q2_ptr + base_n + j * N + offs_n)
            ak = a * kv

            Ppre = tl.load(pst_ptr + pid * C * N * N + j * N * N
                           + offs_n[:, None] * N + offs_n[None, :])
            keys_pre = tl.load(gkbuf_ptr + pid * SNAP * C * N
                               + (j - j0) * C * N
                               + offs_c[:, None] * N + offs_n[None, :])
            P1 = Ppre * a[:, None]
            keys_g = keys_pre * a[None, :]
            if HAS_W:
                wv = tl.load(w_ptr + base_n + j * N + offs_n)
                rv = tl.load(r_ptr + base_n + j * N + offs_n)
                rP = tl.sum(P1 * rv[:, None], axis=0)
                P2 = P1 + wv[:, None] * rP[None, :]
                ks = tl.sum(keys_g * rv[None, :], axis=1)
                keys_g = keys_g + ks[:, None] * wv[None, :]
            else:
                P2 = P1
            slot = offs_c == j
            keys_post = tl.where(slot[:, None], kv[None, :], keys_g)

            da = tl.zeros([N], dtype=tl.float32)
            dwv = tl.zeros([N], dtype=tl.float32)
            drv = tl.zeros([N], dtype=tl.float32)
            dkv = tl.zeros([N], dtype=tl.float32)

            # per-position outputs (post-step values)
            dqtv = tl.load(dqt_ptr + base_n + j * N + offs_n)
            dqt2v = tl.load(dqt2_ptr + base_n + j * N + offs_n)
            dP += qv[:, None] * dqtv[None, :] + q2v[:, None] * dqt2v[None, :]
            dq = tl.sum(P2 * dqtv[None, :], axis=1)
            dq2 = tl.sum(P2 * dqt2v[None, :], axis=1)
            dphiv = tl.load(dphi_ptr + pid * C * C + j * C + offs_c)
            dkeys += dphiv[:, None] * q2v[None, :]
            dq2 += tl.sum(dphiv[:, None] * keys_post, axis=0)

            # keys[j] = k overwrites slot j; then G on keys_pre
            dkv += tl.sum(tl.where(slot[:, None], dkeys, 0.0), axis=0)
            dkeys_g = tl.where(slot[:, None], 0.0, dkeys)
            if HAS_W:
                dks = tl.sum(dkeys_g * wv[None, :], axis=1)
                dwv += tl.sum(dkeys_g * ks[:, None], axis=0)
                dkg = dkeys_g + dks[:, None] * rv[None, :]
                drv += tl.sum(dks[:, None] * (keys_pre * a[None, :]), axis=0)
            else:
                dkg = dkeys_g
            dkeys = dkg * a[None, :]
            da += tl.sum(dkg * keys_pre, axis=0)

            # P2 = (I + w rᵀ) diag(a) P
            if HAS_W:
                drP = tl.sum(dP * wv[:, None], axis=0)
                dwv += tl.sum(dP * rP[None, :], axis=1)
                dP1 = dP + rv[:, None] * drP[None, :]
                drv += tl.sum(drP[None, :] * P1, axis=1)
            else:
                dP1 = dP
            dP = dP1 * a[:, None]
            da += tl.sum(dP1 * Ppre, axis=1)

            # exclusive probe = Ppreᵀ (a ⊙ k)
            dprobev = tl.load(dprobe_ptr + base_n + j * N + offs_n)
            dP += ak[:, None] * dprobev[None, :]
            da += tl.sum(Ppre * (kv[:, None] * dprobev[None, :]), axis=1)
            dkv += tl.sum(Ppre * (a[:, None] * dprobev[None, :]), axis=1)

            # λ = β(rᵀk), β = −(w·k)   (dlam already includes pair-block dλ_w)
            if (not ONES) and HAS_W:
                dlam = tl.load(dlam_ptr + pid * C + j)
                rk = tl.sum(rv * kv)
                wk = tl.sum(wv * kv)
                dbeta = dlam * rk
                drk = dlam * (-wk)
                dwv += -dbeta * kv
                dkv += -dbeta * wv
                drv += drk * kv
                dkv += drk * rv

            tl.store(da_ptr + base_n + j * N + offs_n, da)
            tl.store(dw_ptr + base_n + j * N + offs_n, dwv)
            tl.store(dr_ptr + base_n + j * N + offs_n, drv)
            tl.store(dk_ptr + base_n + j * N + offs_n, dkv)
            tl.store(dq_ptr + base_n + j * N + offs_n, dq)
            tl.store(dq2_ptr + base_n + j * N + offs_n, dq2)


    @triton.jit
    def _phase_a_ow_bwd_kernel(
        alpha_ptr, w_ptr, r_ptr, k_ptr, v_ptr, q_ptr, q2_ptr, lam_ptr,
        z1st_ptr, xist_ptr,
        dz1q_ptr, dbloc_ptr, dz1c_ptr, dxic_ptr,
        da_ptr, dw_ptr, dr_ptr, dk_ptr, dq_ptr, dq2_ptr,
        dvp_ptr, dvq_ptr, dlamp_ptr, gxbuf_ptr,
        NC, P,
        N: tl.constexpr, C: tl.constexpr, PB: tl.constexpr,
        NPB: tl.constexpr, HAS_W: tl.constexpr,
        SNAP: tl.constexpr, NG: tl.constexpr, ATOMIC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pblk = tl.program_id(1)
        qblk = tl.program_id(2)
        if pblk < qblk:
            return
        pb_lin = pblk * (pblk + 1) // 2 + qblk
        T = tl.num_programs(0)
        offs_n = tl.arange(0, N)
        offs_p = pblk * PB + tl.arange(0, PB)
        offs_q = qblk * PB + tl.arange(0, PB)
        lp = tl.arange(0, PB)
        base_n = pid * C * N
        base_p = pid * C * P
        st1p_base = (pid * NPB + pblk) * C * PB * N
        st1q_base = (pid * NPB + qblk) * C * PB * N
        pid64 = pid.to(tl.int64)
        stx_base = ((pid64 * (NPB * (NPB + 1) // 2) + pb_lin)
                    * NG * PB * PB * N * N)
        gx_base = ((pid64 * (NPB * (NPB + 1) // 2) + pb_lin)
                   * SNAP * PB * PB * N * N)
        if ATOMIC:
            part_n = pid * C * N
            part_vp = pid * C * P
            part_vq = pid * C * P
            part_l = pid * C
        else:
            part_n = (pb_lin * T + pid) * C * N
            part_vp = (qblk * T + pid) * C * P
            part_vq = (pblk * T + pid) * C * P
            part_l = (pb_lin * T + pid) * C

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
        if pblk != qblk:
            dXi -= tl.permute(tl.load(
                dxic_ptr + pid * P * P * N * N
                + offs_q[:, None, None, None] * P * N * N
                + offs_p[None, :, None, None] * N * N
                + offs_n[None, None, :, None] * N
                + offs_n[None, None, None, :]), (1, 0, 2, 3))

        for gg in range(NG):
          g = NG - 1 - gg
          j0 = g * SNAP
          Xg = tl.load(xist_ptr + stx_base + g * PB * PB * N * N
                       + lp[:, None, None, None] * PB * N * N
                       + lp[None, :, None, None] * N * N
                       + offs_n[None, None, :, None] * N
                       + offs_n[None, None, None, :])
          # advance SNAP-1 times; last snapshot needs no advance (SNAP=1
          # degenerates to the tail store: per-token storage)
          for jf_off in range(SNAP - 1):
              jf = j0 + jf_off
              tl.store(gxbuf_ptr + gx_base + jf_off * PB * PB * N * N
                       + lp[:, None, None, None] * PB * N * N
                       + lp[None, :, None, None] * N * N
                       + offs_n[None, None, :, None] * N
                       + offs_n[None, None, None, :], Xg)
              af = tl.load(alpha_ptr + base_n + jf * N + offs_n)
              kf = tl.load(k_ptr + base_n + jf * N + offs_n)
              vpf = tl.load(v_ptr + base_p + jf * P + offs_p)
              vqf = tl.load(v_ptr + base_p + jf * P + offs_q)
              akf = af * kf
              lamf = tl.load(lam_ptr + pid * C + jf)
              Z1pf = tl.load(z1st_ptr + st1p_base + jf * PB * N
                             + lp[:, None] * N + offs_n[None, :])
              Z1qf = tl.load(z1st_ptr + st1q_base + jf * PB * N
                             + lp[:, None] * N + offs_n[None, :])
              upf = tl.sum(Z1pf * akf[None, :], axis=1)
              uqf = tl.sum(Z1qf * akf[None, :], axis=1)
              Xg = Xg * (af[:, None] * af[None, :])[None, None, :, :]
              if HAS_W:
                  wf = tl.load(w_ptr + base_n + jf * N + offs_n)
                  rf = tl.load(r_ptr + base_n + jf * N + offs_n)
                  Mrf = tl.sum(Xg * rf[None, None, None, :], axis=3)
                  rMrf = tl.sum(Mrf * rf[None, None, :], axis=2)
                  Xg = (Xg + Mrf[:, :, :, None] * wf[None, None, None, :]
                        + wf[None, None, :, None] * Mrf[:, :, None, :]
                        + rMrf[:, :, None, None]
                        * (wf[:, None] * wf[None, :])[None, None, :, :])
              Wf = upf[:, None] * vqf[None, :] - vpf[:, None] * uqf[None, :]
              kkf = kf[:, None] * kf[None, :]
              Xg = Xg + lamf * Wf[:, :, None, None] * kkf[None, None, :, :]
          tl.store(gxbuf_ptr + gx_base + (SNAP - 1) * PB * PB * N * N
                   + lp[:, None, None, None] * PB * N * N
                   + lp[None, :, None, None] * N * N
                   + offs_n[None, None, :, None] * N
                   + offs_n[None, None, None, :], Xg)
          for jj in range(SNAP):
            j = j0 + SNAP - 1 - jj
            a = tl.load(alpha_ptr + base_n + j * N + offs_n)
            kv = tl.load(k_ptr + base_n + j * N + offs_n)
            vp = tl.load(v_ptr + base_p + j * P + offs_p)
            vq = tl.load(v_ptr + base_p + j * P + offs_q)
            qv = tl.load(q_ptr + base_n + j * N + offs_n)
            q2v = tl.load(q2_ptr + base_n + j * N + offs_n)
            ak = a * kv
            lam = tl.load(lam_ptr + pid * C + j)

            Z1p_pre = tl.load(z1st_ptr + st1p_base + j * PB * N
                              + lp[:, None] * N + offs_n[None, :])
            Z1q_pre = tl.load(z1st_ptr + st1q_base + j * PB * N
                              + lp[:, None] * N + offs_n[None, :])
            Xi_pre = tl.load(gxbuf_ptr + gx_base + (j - j0) * PB * PB * N * N
                             + lp[:, None, None, None] * PB * N * N
                             + lp[None, :, None, None] * N * N
                             + offs_n[None, None, :, None] * N
                             + offs_n[None, None, None, :])
            G1p = Z1p_pre * a[None, :]
            G1q = Z1q_pre * a[None, :]
            aa = a[:, None] * a[None, :]
            M = Xi_pre * aa[None, None, :, :]
            if HAS_W:
                wv = tl.load(w_ptr + base_n + j * N + offs_n)
                rv = tl.load(r_ptr + base_n + j * N + offs_n)
                sp = tl.sum(G1p * rv[None, :], axis=1)
                GZ1p = G1p + sp[:, None] * wv[None, :]
                sq = tl.sum(G1q * rv[None, :], axis=1)
                Mr = tl.sum(M * rv[None, None, None, :], axis=3)
                rMr = tl.sum(Mr * rv[None, None, :], axis=2)
                Lam = (M + Mr[:, :, :, None] * wv[None, None, None, :]
                       + wv[None, None, :, None] * Mr[:, :, None, :]
                       + rMr[:, :, None, None]
                       * (wv[:, None] * wv[None, :])[None, None, :, :])
            else:
                GZ1p = G1p
                Lam = M
            up = tl.sum(Z1p_pre * ak[None, :], axis=1)
            uq = tl.sum(Z1q_pre * ak[None, :], axis=1)
            W = up[:, None] * vq[None, :] - vp[:, None] * uq[None, :]
            kk = kv[:, None] * kv[None, :]
            Xi_post = Lam + lam * W[:, :, None, None] * kk[None, None, :, :]
            Z1p_post = GZ1p + vp[:, None] * kv[None, :]

            dq = tl.zeros([N], dtype=tl.float32)
            dq2 = tl.zeros([N], dtype=tl.float32)
            if qblk == 0:
                dz1qv = tl.load(dz1q_ptr + base_p + j * P + offs_p)
                dZ1p += dz1qv[:, None] * qv[None, :]
                dq += tl.sum(dz1qv[:, None] * Z1p_post, axis=0)
            dBv = tl.load(dbloc_ptr + pid * C * P * P + j * P * P
                          + offs_p[:, None] * P + offs_q[None, :])
            if pblk != qblk:
                dBv -= tl.permute(tl.load(
                    dbloc_ptr + pid * C * P * P + j * P * P
                    + offs_q[:, None] * P + offs_p[None, :]), (1, 0))
            Xq = tl.sum(Xi_post * q2v[None, None, None, :], axis=3)
            XqT = tl.sum(Xi_post * q2v[None, None, :, None], axis=2)
            dq2 += tl.sum(tl.sum(dBv[:, :, None] * (Xq + XqT), axis=1), axis=0)
            dXi += dBv[:, :, None, None] * (q2v[:, None] * q2v[None, :])[None, None, :, :]

            da = tl.zeros([N], dtype=tl.float32)
            dwv = tl.zeros([N], dtype=tl.float32)
            drv = tl.zeros([N], dtype=tl.float32)
            dkv = tl.zeros([N], dtype=tl.float32)

            # Z1p' = GZ1p + vp⊗k  (u-path lands on Z1pre, not GZ1)
            dGZ1p = dZ1p + 0.0
            dGZ1q = dZ1q + 0.0
            dvpv = tl.sum(dZ1p * kv[None, :], axis=1)
            dvqv = tl.sum(dZ1q * kv[None, :], axis=1)
            dkv += (tl.sum(dZ1p * vp[:, None], axis=0)
                    + tl.sum(dZ1q * vq[:, None], axis=0))

            # Xi' = Lam + λ W ⊗ kk
            dW = lam * tl.sum(tl.sum(dXi * kk[None, None, :, :], axis=3),
                              axis=2)
            dkk = lam * tl.sum(tl.sum(dXi * W[:, :, None, None], axis=1),
                               axis=0)
            dlam_w = tl.sum(tl.sum(tl.sum(tl.sum(
                dXi * W[:, :, None, None] * kk[None, None, :, :],
                axis=3), axis=2), axis=1), axis=0)
            dkv += tl.sum(dkk * kv[:, None], axis=0)
            dkv += tl.sum(dkk * kv[None, :], axis=1)
            dup = tl.sum(dW * vq[None, :], axis=1)
            dvqv += tl.sum(dW * up[:, None], axis=0)
            dvpv += -tl.sum(dW * uq[None, :], axis=1)
            duq = -tl.sum(dW * vp[:, None], axis=0)
            dZ1u_p = dup[:, None] * ak[None, :]
            dZ1u_q = duq[:, None] * ak[None, :]
            da += tl.sum(dup[:, None] * Z1p_pre * kv[None, :], axis=0)
            da += tl.sum(duq[:, None] * Z1q_pre * kv[None, :], axis=0)
            dkv += tl.sum(dup[:, None] * Z1p_pre * a[None, :], axis=0)
            dkv += tl.sum(duq[:, None] * Z1q_pre * a[None, :], axis=0)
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
            dZ1p = dG1p * a[None, :] + dZ1u_p
            da += tl.sum(dG1p * Z1p_pre, axis=0)
            dZ1q = dG1q * a[None, :] + dZ1u_q
            da += tl.sum(dG1q * Z1q_pre, axis=0)

            if ATOMIC:
                tl.atomic_add(da_ptr + part_n + j * N + offs_n, da)
                tl.atomic_add(dw_ptr + part_n + j * N + offs_n, dwv)
                tl.atomic_add(dr_ptr + part_n + j * N + offs_n, drv)
                tl.atomic_add(dk_ptr + part_n + j * N + offs_n, dkv)
                tl.atomic_add(dq_ptr + part_n + j * N + offs_n, dq)
                tl.atomic_add(dq2_ptr + part_n + j * N + offs_n, dq2)
                tl.atomic_add(dvp_ptr + part_vp + j * P + offs_p, dvpv)
                tl.atomic_add(dvq_ptr + part_vq + j * P + offs_q, dvqv)
                tl.atomic_add(dlamp_ptr + part_l + j, dlam_w)
            else:
                tl.store(da_ptr + part_n + j * N + offs_n, da)
                tl.store(dw_ptr + part_n + j * N + offs_n, dwv)
                tl.store(dr_ptr + part_n + j * N + offs_n, drv)
                tl.store(dk_ptr + part_n + j * N + offs_n, dkv)
                tl.store(dq_ptr + part_n + j * N + offs_n, dq)
                tl.store(dq2_ptr + part_n + j * N + offs_n, dq2)
                tl.store(dvp_ptr + part_vp + j * P + offs_p, dvpv)
                tl.store(dvq_ptr + part_vq + j * P + offs_q, dvqv)
                tl.store(dlamp_ptr + part_l + j, dlam_w)


OW_SNAP = 8   # default stride-checkpoint interval (see fused_ow_frame)


def _ow_snap():
    """Stride-checkpoint interval; STEP2_OW_SNAP overrides (cloud profile
    sets 1 = per-token storage: no group recompute in the backward, ~SNAP x
    the replay scratch — the right trade on 80 GB cards)."""
    try:
        s = int(os.environ.get("STEP2_OW_SNAP", OW_SNAP))
    except ValueError:
        s = OW_SNAP
    return max(1, s)


def _ow_use_atomic_grads():
    """atomicAdd pair-block grads unless deterministic mode or override.

    STEP2_OW_ATOMIC_GRADS=0/1 wins over torch.use_deterministic_algorithms.
    """
    env = os.environ.get("STEP2_OW_ATOMIC_GRADS")
    if env is not None:
        return env.strip().lower() not in ("0", "false", "no")
    return not torch.are_deterministic_algorithms_enabled()


def _ow_launch_config(P, pb=None, pair_warps=None):
    """2080 Ti heuristic: pb=2 (less Xi spill), 8 warps on pair kernels."""
    if pb is None:
        pb = int(os.environ.get("STEP2_OW_PB", "2"))
    while P % pb:
        pb //= 2
    if pb < 1:
        pb = 1
    if pair_warps is None:
        pair_warps = int(os.environ.get("STEP2_OW_WARPS", "8"))
    return pb, pair_warps, 4


def _ow_bwd_alloc_bytes(B, NC, C, P, N, pb=2, atomic=None):
    """Peak bytes allocated by phase_a_ow[_frame]_fused_backward (replay
    outputs omitted — STORE=1 skips those stores and the host no longer
    materializes them)."""
    if atomic is None:
        atomic = _ow_use_atomic_grads()
    while P % pb:
        pb //= 2
    npb = max(P // pb, 1)
    nblks = npb * (npb + 1) // 2
    T = B * NC
    snap = _ow_snap()
    ng = C // snap
    xi = T * nblks * (ng + snap) * pb * pb * N * N * 4   # Xist + gxbuf
    z1st = T * npb * C * pb * N * 4
    pst = T * C * N * N * 4
    keyst = T * ng * C * N * 4
    gkbuf = T * snap * C * N * 4
    if atomic:
        parts_n = 6 * T * C * N * 4
        parts_v = 2 * T * C * P * 4
        parts_l = T * C * 4
    else:
        parts_n = 6 * nblks * T * C * N * 4
        parts_v = 2 * npb * T * C * P * 4
        parts_l = nblks * T * C * 4
    return xi + z1st + pst + keyst + gkbuf + parts_n + parts_v + parts_l


def _ow_bwd_nsplit(B, NC, C, P, N, device, pb=2):
    """How many batch tiles the fused adjoint needs.

    Default cap used to be a flat 1.5 GB, which serialized a full
    replay+reverse on the frame LM cell (P=8, BH=512) while several GB of
    the 11 GB card sat idle. Use free memory when STEP2_OW_SCRATCH_GB is
    unset; the env var remains an explicit override.
    """
    est = _ow_bwd_alloc_bytes(B, NC, C, P, N, pb=pb)
    env = os.environ.get("STEP2_OW_SCRATCH_GB")
    if env is not None:
        cap = max(int(float(env) * 1e9), 1)
    else:
        # mem_get_info reports driver-free only; blocks the caching
        # allocator holds but is not using (reserved - allocated) can also
        # serve this allocation, and at steady state they are most of it.
        free, _ = torch.cuda.mem_get_info(device)
        free += (torch.cuda.memory_reserved(device)
                 - torch.cuda.memory_allocated(device))
        # The estimate is the allocation we are about to make. Leave 1.2 GB
        # for fragmentation and the rest of the block backward.
        cap = max(int(free) - 1_200_000_000, 1)
    return max(1, -(-est // cap))


def _k3(kend, probe):
    """K3[b,c,s,(i j n)] = kend_i kend_j probe_n, flattened to N³."""
    kk = kend.unsqueeze(-1) * kend.unsqueeze(-2)            # [b,c,s,N,N]
    k3 = kk.unsqueeze(-1) * probe.unsqueeze(-2).unsqueeze(-2)
    return k3.reshape(*kend.shape[:-1], -1)                 # [b,c,s,N³]


def _ow_T(lam, v, kend, probe, s_chunk=16):
    """T[b,c,p,(i j n)] = Σ_s (λ_s v_s[p]) K3_s — one matmul per s-slice.

    s-sliced so the K3 intermediate stays bounded (a single 5-operand einsum
    materializes an s-resolved rank-6 intermediate — ~8.6 GB at L=1024 eval,
    the OOM that killed the first overwrite cell)."""
    B, NC, C = lam.shape
    P, N = v.shape[-1], kend.shape[-1]
    out = None
    for s0 in range(0, C, s_chunk):
        sl = slice(s0, s0 + s_chunk)
        lv = (lam[..., sl].unsqueeze(-1) * v[:, :, sl])      # [b,c,s,P]
        part = lv.transpose(-1, -2) @ _k3(kend[:, :, sl], probe[:, :, sl])
        out = part if out is None else out + part
    return out.reshape(B, NC, P, N, N, N)


def _ow_T_vjp(dT, lam, v, kend, probe, s_chunk=16):
    """VJP of _ow_T via the same K3 matmul form, s-sliced."""
    B, NC, C = lam.shape
    P, N = v.shape[-1], kend.shape[-1]
    dTf = dT.reshape(B, NC, P, N * N * N)
    outs = [[], [], [], []]
    for s0 in range(0, C, s_chunk):
        sl = slice(s0, s0 + s_chunk)
        la, vs = lam[..., sl], v[:, :, sl]
        ke, pr = kend[:, :, sl], probe[:, :, sl]
        k3 = _k3(ke, pr)                                     # [b,c,s,N³]
        R = k3 @ dTf.transpose(-1, -2)                       # [b,c,s,P]
        outs[0].append((R * vs).sum(-1))                     # dlam
        outs[1].append(la.unsqueeze(-1) * R)                 # dv
        # dK3 = (λv)ᵀ-weighted dT rows: [b,c,s,N,N,N]
        lv = la.unsqueeze(-1) * vs
        dk3 = (lv @ dTf).reshape(*la.shape, N, N, N)
        dke = (torch.einsum("bcsijn,bcsj,bcsn->bcsi", dk3, ke, pr)
               + torch.einsum("bcsijn,bcsi,bcsn->bcsj", dk3, ke, pr))
        outs[2].append(dke)
        outs[3].append(torch.einsum("bcsijn,bcsi,bcsj->bcsn", dk3, ke, ke))
    return (torch.cat(outs[0], dim=2), torch.cat(outs[1], dim=2),
            torch.cat(outs[2], dim=2), torch.cat(outs[3], dim=2))


def phase_a_ow_fused_forward(alpha, w, r, k, v, q, q2, weight="ones",
                             pb=None, num_warps=None):
    """Fused Phase A (two-kernel). Inputs [B, NC, C, ·] fp32 CUDA.

    Returns the same tuple as scan_ow._phase_a_ow:
    (qt, qt2, z1q, probe, lam, Bloc, phi, T, Pc, Z1c, Xi2c) plus kend.
    """
    B, NC, C, N = alpha.shape
    P = v.shape[-1]
    pb, pair_warps, keys_warps = _ow_launch_config(P, pb, num_warps)
    npb = P // pb
    T = B * NC
    snap = _ow_snap()
    dev = alpha.device
    has_w = w is not None
    ones = weight == "ones"
    dummy = alpha

    def ne(*s):
        return torch.empty(*s, device=dev)

    qt, qt2 = ne(B, NC, C, N), ne(B, NC, C, N)
    z1q = ne(B, NC, C, P)
    probe, kend = ne(B, NC, C, N), ne(B, NC, C, N)
    lam = ne(B, NC, C)
    Bloc = ne(B, NC, C, P, P)
    phi = ne(B, NC, C, C)
    Pc, Z1c = ne(B, NC, N, N), ne(B, NC, P, N)
    Xic = ne(B, NC, P, P, N, N)
    keys_args = [t.contiguous().float() for t in
                 (alpha, w if has_w else dummy, r if has_w else dummy,
                  k, q, q2)]
    _keys_ow_kernel[(T,)](
        *keys_args, qt, qt2, probe, lam, phi, kend, Pc,
        dummy, dummy,
        NC, N=N, C=C, STORE=0, HAS_W=int(has_w), ONES=int(ones),
        SNAP=snap, NG=C // snap, num_warps=keys_warps)
    pair_args = [t.contiguous().float() for t in
                 (alpha, w if has_w else dummy, r if has_w else dummy,
                  k, v, q, q2)]
    _phase_a_ow_kernel[(T, npb, npb)](
        *pair_args, lam, z1q, Bloc, Z1c, Xic,
        dummy, dummy,
        NC, P, N=N, C=C, PB=pb, NPB=npb, STORE=0, HAS_W=int(has_w),
        SNAP=snap, NG=C // snap, num_warps=pair_warps)
    Tm = _ow_T(lam, v.contiguous().float(), kend, probe)
    return (qt, qt2, z1q, probe, lam, Bloc, phi, Tm, Pc, Z1c,
            Xic.view(B, NC, P * P, N, N), kend)


def phase_a_ow_fused_backward(inputs, grads, has_w=True, ones=True,
                              pb=None, num_warps=None):
    """Fused adjoint: replay both kernels with state capture, pair-block
    reverse (emits per-block dλ partials), then the keys reverse consuming
    the summed dλ. Pair-block grads use atomicAdd unless deterministic
    algorithms are on (or STEP2_OW_ATOMIC_GRADS=0)."""
    alpha, w, r, k, v, q, q2, kend, probe, lam = [
        t.contiguous().float() for t in inputs]
    B, NC, C, N = alpha.shape
    P = v.shape[-1]
    pb, pair_warps, keys_warps = _ow_launch_config(P, pb, num_warps)
    npb = P // pb
    nblks = npb * (npb + 1) // 2      # triangular pair-block grid
    T = B * NC
    dev = alpha.device
    dummy = alpha

    def ne(*s):
        return torch.empty(*s, device=dev)

    g = [t.contiguous().float() if t is not None else None for t in grads]

    def zn():
        return torch.zeros(B, NC, C, N, device=dev)

    def zp():
        return torch.zeros(B, NC, C, P, device=dev)

    dqt = g[0] if g[0] is not None else zn()
    dqt2 = g[1] if g[1] is not None else zn()
    dz1q = g[2] if g[2] is not None else zp()
    dprobe = g[3] if g[3] is not None else zn()
    dlam = g[4] if g[4] is not None else torch.zeros(B, NC, C, device=dev)
    dBloc = (g[5] if g[5] is not None
             else torch.zeros(B, NC, C, P, P, device=dev))
    dphi = (g[6] if g[6] is not None
            else torch.zeros(B, NC, C, C, device=dev))
    dT = g[7]
    dPc = g[8] if g[8] is not None else torch.zeros(B, NC, N, N, device=dev)
    dZ1c = g[9] if g[9] is not None else torch.zeros(B, NC, P, N, device=dev)
    dXic = (g[10] if g[10] is not None
            else torch.zeros(B, NC, P * P, N, N, device=dev))

    # T-VJP before replay scratch so the K3 intermediate does not sit
    # on top of Xist/gxbuf (saves ~0.5 GB at LM dims).
    dv_T = torch.zeros(B, NC, C, P, device=dev)
    dkend = torch.zeros(B, NC, C, N, device=dev)
    if dT is not None:
        dlam_T, dv_T, dkend, dprobe_T = _ow_T_vjp(dT, lam, v, kend, probe)
        dlam = dlam + dlam_T
        dprobe = dprobe + dprobe_T

    # replay: STORE=1 writes only checkpoints (Pst/Keyst/Z1st/Xist).
    # Output buffers are dummy — the kernels skip those stores.
    snap = _ow_snap()
    if C % snap:
        raise ValueError(f"chunk C={C} must be divisible by OW_SNAP={snap}")
    ng = C // snap
    Pst = ne(T, C, N, N)
    Keyst = ne(T, ng, C, N)
    gkbuf = ne(T, snap, C, N)
    Z1st = ne(T * npb, C, pb, N)
    Xist = ne(T * nblks, ng, pb, pb, N, N)
    gxbuf = ne(T * nblks, snap, pb, pb, N, N)
    keys_args = (alpha, w if has_w else dummy, r if has_w else dummy,
                 k, q, q2)
    _keys_ow_kernel[(T,)](
        *keys_args, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        Pst, Keyst,
        NC, N=N, C=C, STORE=1, HAS_W=int(has_w), ONES=int(ones),
        SNAP=snap, NG=ng, num_warps=keys_warps)
    pair_args = (alpha, w if has_w else dummy, r if has_w else dummy,
                 k, v, q, q2)
    _phase_a_ow_kernel[(T, npb, npb)](
        *pair_args, lam, dummy, dummy, dummy, dummy,
        Z1st, Xist,
        NC, P, N=N, C=C, PB=pb, NPB=npb, STORE=1, HAS_W=int(has_w),
        SNAP=snap, NG=ng, num_warps=pair_warps)

    atomic = _ow_use_atomic_grads()
    if atomic:
        parts_n = [torch.zeros(T, C, N, device=dev) for _ in range(6)]
        dvp_part = torch.zeros(T, C, P, device=dev)
        dvq_part = torch.zeros(T, C, P, device=dev)
        dlam_part = torch.zeros(T, C, device=dev)
    else:
        parts_n = [ne(nblks, T, C, N) for _ in range(6)]
        dvp_part, dvq_part = [torch.zeros(npb, T, C, P, device=dev)
                              for _ in range(2)]
        dlam_part = ne(nblks, T, C)
    _phase_a_ow_bwd_kernel[(T, npb, npb)](
        *pair_args, lam, Z1st, Xist,
        dz1q, dBloc, dZ1c, dXic,
        *parts_n, dvp_part, dvq_part, dlam_part, gxbuf,
        NC, P, N=N, C=C, PB=pb, NPB=npb, HAS_W=int(has_w),
        SNAP=snap, NG=ng, ATOMIC=int(atomic), num_warps=pair_warps)
    if atomic:
        da, dw, dr, dk, dq, dq2 = [p.view(B, NC, C, N) for p in parts_n]
        dv = (dvp_part + dvq_part).view(B, NC, C, P) + dv_T
        dlam_total = dlam + dlam_part.view(B, NC, C)
    else:
        da, dw, dr, dk, dq, dq2 = [
            p.sum(dim=0).view(B, NC, C, N) for p in parts_n]
        dv = (dvp_part.sum(dim=0) + dvq_part.sum(dim=0)).view(B, NC, C, P) + dv_T
        dlam_total = dlam + dlam_part.sum(dim=0).view(B, NC, C)

    # keys reverse: single owner per (lane × chunk) — direct stores
    kg = [ne(B, NC, C, N) for _ in range(6)]
    _keys_ow_bwd_kernel[(T,)](
        *keys_args, Pst, Keyst,
        dqt, dqt2, dprobe, dlam_total, dphi, dkend, dPc,
        *kg, gkbuf,
        NC, N=N, C=C, HAS_W=int(has_w), ONES=int(ones),
        SNAP=snap, NG=ng, num_warps=keys_warps)
    da = da + kg[0]
    dw = dw + kg[1]
    dr = dr + kg[2]
    dk = dk + kg[3]
    dq = dq + kg[4]
    dq2 = dq2 + kg[5]
    if not has_w:
        dw = dr = None
    return da, dw, dr, dk, dv, dq, dq2


FUSED_OW_BACKWARD = True


class _FusedPhaseAOW(torch.autograd.Function):
    """Fused overwrite Phase A; backward is the fused adjoint or eager
    recompute through scan_ow._phase_a_ow when FUSED_OW_BACKWARD is False."""

    @staticmethod
    def forward(ctx, alpha, w, r, k, v, q, q2, weight_ones):
        ctx.has_w = w is not None
        ctx.ones = bool(weight_ones.item())
        weight = "ones" if ctx.ones else "beta_r"
        outs = phase_a_ow_fused_forward(alpha, w, r, k, v, q, q2,
                                        weight=weight)
        kend = outs[-1]
        outs = outs[:-1]
        ctx.save_for_backward(alpha, w if ctx.has_w else alpha,
                              r if ctx.has_w else alpha, k, v, q, q2,
                              kend, outs[3], outs[4])
        return outs

    @staticmethod
    def backward(ctx, *grads):
        # read saved_tensors exactly ONCE: under an outer (full-scan)
        # checkpoint, each access triggers an unpack hook and a second
        # access raises CheckpointError
        saved = ctx.saved_tensors
        if FUSED_OW_BACKWARD:
            alpha = saved[0]
            B, NC, C, N = alpha.shape
            P = saved[4].shape[-1]
            nsplit = _ow_bwd_nsplit(B, NC, C, P, N, alpha.device)
            if nsplit == 1:
                return phase_a_ow_fused_backward(
                    saved, grads, has_w=ctx.has_w,
                    ones=ctx.ones) + (None,)
            step = -(-B // nsplit)
            parts = []
            for i in range(0, B, step):
                sl = slice(i, i + step)
                s_inputs = [t[sl] for t in saved]
                s_grads = [None if g is None else g[sl] for g in grads]
                parts.append(phase_a_ow_fused_backward(
                    s_inputs, s_grads, has_w=ctx.has_w, ones=ctx.ones))
            merged = tuple(
                None if parts[0][j] is None
                else torch.cat([p[j] for p in parts], dim=0)
                for j in range(7))
            return merged + (None,)
        from .scan_ow import _phase_a_ow
        saved = list(saved[:7])
        if not ctx.has_w:
            saved[1] = saved[2] = None
        inputs = [None if t is None else t.detach().requires_grad_(True)
                  for t in saved]
        weight = "ones" if ctx.ones else "beta_r"
        with torch.enable_grad():
            outs = _phase_a_ow(*inputs, weight)
        live = [t for t in inputs if t is not None]
        pairs = [(o, g) for o, g in zip(outs, grads) if o.requires_grad]
        gs = list(torch.autograd.grad(
            [p[0] for p in pairs], live, [p[1] for p in pairs],
            allow_unused=True))
        return tuple(gs.pop(0) if t is not None else None
                     for t in inputs) + (None,)


def phase_a_ow_fused(alpha, w, r, k, v, q, q2, weight="ones"):
    flag = torch.tensor(1.0 if weight == "ones" else 0.0, device=alpha.device)
    return _FusedPhaseAOW.apply(alpha, w, r, k, v, q, q2, flag)


def fused_ow_supported(w, r, alpha):
    return (HAS_TRITON and (w is None) == (r is None)
            and alpha.is_cuda and alpha.shape[-1] == 16)
