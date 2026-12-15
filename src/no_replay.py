"""FP32 Triton signed-area scan without tokenwise area replay.

H[t,i] is the key written at i after transitions i+1 through t. Transport
each key once, shared by all value channels. Project H onto the three queries
to obtain C, A, B. For each value channel p the second read is the signed
area of the increments (A[t,i]*V[i,p], B[t,i]*V[i,p]), in i order.
For multiple chunks we also transport a basis to read from the incoming
state. Only the boundary scan is sequential across chunks. It stores one
area matrix per channel per boundary, never one per token.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _transport(Alpha, W, R, K, Q, QA, QB, H, Proj, End,
               L: tl.constexpr, S: tl.constexpr, N: tl.constexpr, SAVE: tl.constexpr):
    bh = tl.program_id(0)
    start = tl.program_id(1) * S
    i = start + tl.arange(0, S)
    n = tl.arange(0, N)
    # K=None transports the identity, with one row per original coordinate.
    D: tl.constexpr = N if K is None else L
    if K is None:
        x = (i[:, None] == n[None, :]).to(tl.float32)
    else:
        x = tl.zeros((S, N), tl.float32)
    for t in range(start, L):
        idx = (bh * L + t) * N + n
        a = tl.load(Alpha + idx)
        w = tl.load(W + idx)
        r = tl.load(R + idx)
        z = x * a[None, :]
        er = tl.sum(z * r[None, :], axis=1)
        x = z + er[:, None] * w[None, :]
        if K is not None:
            k = tl.load(K + idx)
            x = tl.where(i[:, None] == t, k[None, :], x)
        if SAVE:
            if K is None:
                row = (bh * L + t) * N
                tl.store(H + (row + i[:, None]) * N + n[None, :], x)
            else:
                row = bh * (L * (L + 1) // 2) + t * (t + 1) // 2
                tl.store(H + (row + i[:, None]) * N + n[None, :], x, i[:, None] <= t)
        q = tl.load(Q + idx)
        qa = tl.load(QA + idx)
        qb = tl.load(QB + idx)
        dest = (bh * 3 * L + t) * D + i
        tl.store(Proj + dest, tl.sum(x * q[None, :], axis=1), i < D)
        tl.store(Proj + dest + L * D, tl.sum(x * qa[None, :], axis=1), i < D)
        tl.store(Proj + dest + 2 * L * D, tl.sum(x * qb[None, :], axis=1), i < D)
    if End is not None:
        tl.store(End + (bh * D + i[:, None]) * N + n[None, :], x, i[:, None] < D)


@triton.jit
def _transport_bwd(Alpha, W, R, Q, QA, QB, H, DProj, DEnd, DA, DW, DR, DK, DQ, DQA, DQB,
                   L: tl.constexpr, S: tl.constexpr, N: tl.constexpr):
    bh = tl.program_id(0)
    i = tl.arange(0, S)
    n = tl.arange(0, N)
    D: tl.constexpr = N if DK is None else L
    rows: tl.constexpr = L * N if DK is None else L * (L + 1) // 2
    base = bh * rows
    last = (base + rows - D + i[:, None]) * N + n[None, :]
    x = tl.load(H + last, i[:, None] < D, 0.)
    if DEnd is None:
        dx = tl.zeros((S, N), tl.float32)
    else:
        dx = tl.load(DEnd + (bh * D + i[:, None]) * N + n[None, :], i[:, None] < D, 0.)
    for j in range(L):
        t = L - 1 - j
        idx = (bh * L + t) * N + n
        src = (bh * 3 * L + t) * D + i
        dc = tl.load(DProj + src, i < D, 0.)
        da = tl.load(DProj + src + L * D, i < D, 0.)
        db = tl.load(DProj + src + 2 * L * D, i < D, 0.)
        q = tl.load(Q + idx)
        qa = tl.load(QA + idx)
        qb = tl.load(QB + idx)
        tl.store(DQ + idx, tl.sum(x * dc[:, None], axis=0))
        tl.store(DQA + idx, tl.sum(x * da[:, None], axis=0))
        tl.store(DQB + idx, tl.sum(x * db[:, None], axis=0))
        dx += dc[:, None] * q[None, :] + da[:, None] * qa[None, :] + db[:, None] * qb[None, :]
        if DK is None:
            prev = (base + (t - 1) * N + i[:, None]) * N + n[None, :]
            eye = (i[:, None] == n[None, :]).to(tl.float32)
            x = tl.load(H + prev, t > 0, eye)
        else:
            tl.store(DK + idx, tl.sum(tl.where(i[:, None] == t, dx, 0.), axis=0))
            prev = (base + (t - 1) * t // 2 + i[:, None]) * N + n[None, :]
            x = tl.load(H + prev, i[:, None] < t, 0.)
        a = tl.load(Alpha + idx)
        w = tl.load(W + idx)
        r = tl.load(R + idx)
        z = x * a[None, :]
        er = tl.sum(z * r[None, :], axis=1)
        ds = tl.sum(dx * w[None, :], axis=1)
        dz = dx + ds[:, None] * r[None, :]
        tl.store(DW + idx, tl.sum(dx * er[:, None], axis=0))
        tl.store(DR + idx, tl.sum(z * ds[:, None], axis=0))
        tl.store(DA + idx, tl.sum(x * dz, axis=0))
        dx = dz * a[None, :]
        if DK is not None:
            dx = tl.where(i[:, None] < t, dx, 0.)


@triton.jit
def _read(Proj, V, Y, Area, AEnd, BEnd,
          L: tl.constexpr, P: tl.constexpr, T: tl.constexpr, SAVE: tl.constexpr):
    bh = tl.program_id(0)
    t = tl.program_id(1) * T + tl.arange(0, T)
    p = tl.arange(0, P)
    acc_a = tl.zeros((T, P), tl.float32)
    acc_b = tl.zeros((T, P), tl.float32)
    y = tl.zeros((T, P), tl.float32)
    area = tl.zeros((T, P), tl.float32)
    for i in range(0, tl.minimum((tl.program_id(1) + 1) * T, L)):
        src = (bh * 3 * L + t) * L + i
        c = tl.load(Proj + src, t < L, 0.)
        a = tl.load(Proj + src + L * L, t < L, 0.)
        b = tl.load(Proj + src + 2 * L * L, t < L, 0.)
        v = tl.load(V + (bh * L + i) * P + p)
        y += c[:, None] * v[None, :]
        area += (acc_a * b[:, None] - acc_b * a[:, None]) * v[None, :]
        acc_a += a[:, None] * v[None, :]
        acc_b += b[:, None] * v[None, :]
    dest = (bh * L + t[:, None]) * P + p[None, :]
    tl.store(Y + dest, y, t[:, None] < L)
    tl.store(Area + dest, 0.5 * area, t[:, None] < L)
    if SAVE:
        tl.store(AEnd + dest, acc_a, t[:, None] < L)
        tl.store(BEnd + dest, acc_b, t[:, None] < L)


@triton.jit
def _read_bwd(Proj, V, DY, DArea, AEnd, BEnd, DAEnd, DBEnd, DProj, DV,
              L: tl.constexpr, P: tl.constexpr, T: tl.constexpr):
    bh = tl.program_id(0)
    tile = tl.program_id(1)
    t = tile * T + tl.arange(0, T)
    p = tl.arange(0, P)
    idx = (bh * L + t[:, None]) * P + p[None, :]
    dy = tl.load(DY + idx, t[:, None] < L, 0.)
    g = tl.load(DArea + idx, t[:, None] < L, 0.)
    # At each i, the derivative uses half the difference between the
    # remaining and preceding sums. Exclude i itself in both directions.
    a_mid = 0.5 * tl.load(AEnd + idx, t[:, None] < L, 0.)
    b_mid = 0.5 * tl.load(BEnd + idx, t[:, None] < L, 0.)
    if DAEnd is not None:
        da_end = tl.load(DAEnd + idx, t[:, None] < L, 0.)
        db_end = tl.load(DBEnd + idx, t[:, None] < L, 0.)
    for i in range(0, tl.minimum((tile + 1) * T, L)):
        src = (bh * 3 * L + t) * L + i
        c = tl.load(Proj + src, t < L, 0.)
        a = tl.load(Proj + src + L * L, t < L, 0.)
        b = tl.load(Proj + src + 2 * L * L, t < L, 0.)
        v = tl.load(V + (bh * L + i) * P + p)
        av = a[:, None] * v[None, :]
        bv = b[:, None] * v[None, :]
        dav = (b_mid - 0.5 * bv) * g
        dbv = (0.5 * av - a_mid) * g
        if DAEnd is not None:
            dav += da_end
            dbv += db_end
        a_mid -= av
        b_mid -= bv
        dv = dy * c[:, None] + dav * a[:, None] + dbv * b[:, None]
        tl.store(DV + ((tile * tl.num_programs(0) + bh) * L + i) * P + p, tl.sum(dv, axis=0))
        # The transport maps future writes to exactly zero. Drop their adjoints.
        tl.store(DProj + src, tl.where(t >= i, tl.sum(dy * v[None, :], axis=1), 0.), t < L)
        tl.store(DProj + src + L * L, tl.where(t >= i, tl.sum(dav * v[None, :], axis=1), 0.), t < L)
        tl.store(DProj + src + 2 * L * L, tl.where(t >= i, tl.sum(dbv * v[None, :], axis=1), 0.), t < L)


class _Transport(torch.autograd.Function):
    @staticmethod
    def forward(ctx, alpha, w, r, k, q, qa, qb, need_end, save):
        bh, length, n = alpha.shape
        basis = k is None
        d = n if basis else length
        rows = length * n if basis else length * (length + 1) // 2
        h = alpha.new_empty((bh, rows, n)) if save else None
        # Tiles start at their first write, so earlier projection entries are zero.
        proj = alpha.new_zeros((bh, 3, length, d))
        end = alpha.new_empty((bh, d, n)) if need_end else None
        tile = n if basis else 32
        _transport[(bh, triton.cdiv(d, tile))](alpha, w, r, k, q, qa, qb, h, proj, end,
                                               length, tile, n, save, num_warps=1)
        if save:
            ctx.basis = basis
            ctx.save_for_backward(alpha, w, r, q, qa, qb, h)
        return proj, end

    @staticmethod
    def backward(ctx, dproj, dend):
        alpha, w, r, q, qa, qb, h = ctx.saved_tensors
        bh, length, n = alpha.shape
        tile = n if ctx.basis else triton.next_power_of_2(length)
        da, dw, dr, dq, dqa, dqb = [torch.empty_like(alpha) for _ in range(6)]
        dk = None if ctx.basis else torch.empty_like(alpha)
        _transport_bwd[(bh,)](alpha, w, r, q, qa, qb, h, dproj.contiguous(),
                              None if dend is None else dend.contiguous(),
                              da, dw, dr, dk, dq, dqa, dqb, length, tile, n, num_warps=1)
        return da, dw, dr, dk, dq, dqa, dqb, None, None


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, proj, v, cross, save):
        bh, length, p = v.shape
        y, area = torch.empty_like(v), torch.empty_like(v)
        totals = save or cross
        a, b = (torch.empty_like(v), torch.empty_like(v)) if totals else (None, None)
        tile = 8
        _read[(bh, triton.cdiv(length, tile))](proj, v, y, area, a, b, length, p,
                                               tile, totals, num_warps=1)
        if save:
            ctx.save_for_backward(proj, v, a, b)
        return y, area, a if cross else None, b if cross else None

    @staticmethod
    def backward(ctx, dy, darea, da, db):
        proj, v, a, b = ctx.saved_tensors
        bh, length, p = v.shape
        tile = 4
        count = triton.cdiv(length, tile)
        dv = v.new_zeros((count, *v.shape))
        dproj = torch.zeros_like(proj)
        _read_bwd[(bh, count)](proj, v, dy.contiguous(), darea.contiguous(), a, b,
                               None if da is None else da.contiguous(),
                               None if db is None else db.contiguous(),
                               dproj, dv, length, p, tile, num_warps=1)
        return dproj, dv.sum(0), None, None


@triton.jit
def _carry(M, Z, A, S0, O0, Starts, Areas, ST, OT, chunks, P: tl.constexpr, N: tl.constexpr):
    # One program per (head, value). M stores the transpose of the chunk map.
    bh = tl.program_id(0)
    p = tl.program_id(1)
    i = tl.arange(0, N)
    ij = i[:, None] * N + i[None, :]
    s = tl.load(S0 + (bh * P + p) * N + i)
    o = tl.load(O0 + (bh * P + p) * N * N + ij)
    for c in range(chunks):
        t = bh * chunks + c
        off = (t * P + p) * N
        tl.store(Starts + off + i, s)
        tl.store(Areas + off * N + ij, o)
        m = tl.load(M + t * N * N + ij)
        z = tl.load(Z + off + i)
        a = tl.load(A + off * N + ij)
        u = tl.sum(s[:, None] * m, 0)
        om = tl.dot(o, m, input_precision="ieee")
        raw = tl.dot(tl.trans(m), om, input_precision="ieee") + u[:, None] * z[None, :]
        o = a + 0.5 * (raw - tl.trans(raw))
        s = u + z
    tl.store(ST + (bh * P + p) * N + i, s)
    tl.store(OT + (bh * P + p) * N * N + ij, o)


@triton.jit
def _carry_bwd(M, Z, Starts, Areas, DStarts, DAreas, DST, DOT,
               DM, DZ, DA, DS0, DO0, chunks, P: tl.constexpr, N: tl.constexpr):
    bh = tl.program_id(0)
    p = tl.program_id(1)
    i = tl.arange(0, N)
    ij = i[:, None] * N + i[None, :]
    ds = tl.load(DST + (bh * P + p) * N + i)
    do = tl.load(DOT + (bh * P + p) * N * N + ij)
    for j in range(chunks):
        t = (bh + 1) * chunks - 1 - j
        off = (t * P + p) * N
        s = tl.load(Starts + off + i)
        o = tl.load(Areas + off * N + ij)
        m = tl.load(M + t * N * N + ij)
        z = tl.load(Z + off + i)
        u = tl.sum(s[:, None] * m, 0)
        d = 0.5 * (do - tl.trans(do))
        du = ds + tl.sum(d * z[None, :], 1)
        dz = ds - tl.sum(d * u[None, :], 1)
        # With skew O and D, d(M^T O M)/dM contracted with D is -2 O M D.
        md = tl.dot(m, d, input_precision="ieee")
        dm = s[:, None] * du[None, :] - 2.0 * tl.dot(o, md, input_precision="ieee")
        tl.store(DM + off * N + ij, dm)
        tl.store(DZ + off + i, dz)
        tl.store(DA + off * N + ij, d)
        ds = tl.load(DStarts + off + i) + tl.sum(m * du[None, :], 1)
        do = tl.load(DAreas + off * N + ij) + tl.dot(md, tl.trans(m), input_precision="ieee")
    tl.store(DS0 + (bh * P + p) * N + i, ds)
    tl.store(DO0 + (bh * P + p) * N * N + ij, do)


class _Carry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, z, a, s0, o0):
        bh, p, n = s0.shape
        chunks = len(m) // bh
        s, o = torch.empty_like(z), torch.empty_like(a)
        st, ot = torch.empty_like(s0), torch.empty_like(o0)
        _carry[(bh, p)](m, z, a, s0, o0, s, o, st, ot, chunks, p, n, num_warps=1)
        ctx.save_for_backward(m, z, s, o)
        return s, o, st, ot

    @staticmethod
    def backward(ctx, ds, do, dst, dot):
        m, z, s, o = ctx.saved_tensors
        bh, p, n = dst.shape
        dm, dz, da = torch.empty_like(o), torch.empty_like(z), torch.empty_like(o)
        ds0, do0 = z.new_empty(dst.shape), z.new_empty(dot.shape)
        _carry_bwd[(bh, p)](m, z, s, o, ds.contiguous(), do.contiguous(),
                            dst.contiguous(), dot.contiguous(), dm, dz, da, ds0, do0,
                            len(m) // bh, p, n, num_warps=1)
        return dm.sum(1), dz, da, ds0, do0


@triton.jit
def _summary_kernel(End, V, Z, A, DEnd, DV, L: tl.constexpr, T: tl.constexpr,
                    P: tl.constexpr, N: tl.constexpr):
    # Each program needs just the writes in one chunk's final frame for
    # one value. B_i = sum of earlier writes minus sum of later writes.
    # Z = sum W_i, A = B^T W / 2. B and W never leave the registers.
    bh = tl.program_id(0)
    p = tl.program_id(1)
    i = tl.arange(0, T)
    n = tl.arange(0, N)
    ij = n[:, None] * N + n[None, :]
    idx = (bh * L + i[:, None]) * N + n[None, :]
    vid = (bh * L + i) * P + p
    off = (bh * P + p) * N
    end = tl.load(End + idx, i[:, None] < L, 0.)
    v = tl.load(V + vid, i < L, 0.)
    writes = end * v[:, None]
    total = tl.sum(writes, 0)
    b = 2.0 * tl.cumsum(writes, 0) - writes - total[None, :]
    if DEnd is None:
        raw = tl.dot(tl.trans(b), writes, input_precision="ieee")
        tl.store(Z + off + n, total)
        tl.store(A + off * N + ij, 0.25 * (raw - tl.trans(raw)))
    else:
        dz = tl.load(Z + off + n)
        da = tl.load(A + off * N + ij)
        d = 0.5 * (da - tl.trans(da))
        dw = dz[None, :] + tl.dot(b, d, input_precision="ieee")
        tl.store(DV + vid, tl.sum(dw * end, 1), i < L)
        tl.store(DEnd + p * tl.num_programs(0) * L * N + idx,
                 dw * v[:, None], i[:, None] < L)


class _Summary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, end, v):
        bh, length, p = v.shape
        n = end.shape[-1]
        z = v.new_empty((bh, p, n))
        a = v.new_empty((bh, p, n, n))
        ctx.tile = max(16, triton.next_power_of_2(length))
        _summary_kernel[(bh, p)](end, v, z, a, None, None, length, ctx.tile, p, n, num_warps=1)
        ctx.save_for_backward(end, v)
        return z, a

    @staticmethod
    def backward(ctx, dz, da):
        end, v = ctx.saved_tensors
        bh, length, p = v.shape
        parts = v.new_empty((p, *end.shape))
        dv = torch.empty_like(v)
        _summary_kernel[(bh, p)](end, v, dz.contiguous(), da.contiguous(), parts, dv,
                                 length, ctx.tile, p, end.shape[-1], num_warps=1)
        return parts.sum(0), dv


@torch.compiler.disable
def scan_no_replay(log_alpha, w, r, k, v, q, qa, qb, state0, chunk, return_state):
    """CUDA FP32, folded heads. All writes and states stay differentiable."""
    bh, length, n = k.shape
    p = v.shape[-1]
    # Cap local work even when the caller supplies the entire length as chunk.
    size = min(chunk, length, 38 if length <= 38 else 32)
    chunks = triton.cdiv(length, size)
    pad = chunks * size - length

    def split(x):
        # Pad log_alpha and all rank-one factors with zero: G=I, write=0.
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        return x.contiguous().view(bh * chunks, size, -1)

    def join(x):
        return x.view(bh, chunks * size, p)[:, :length]

    args = (log_alpha, w, r, k, v, q, qa, qb)
    save = torch.is_grad_enabled() and any(x.requires_grad for x in args)
    with torch.autocast("cuda", enabled=False):
        log_a, w, r, k, v, q, qa, qb = map(split, args)
        alpha = log_a.exp()
        cross = chunks > 1 or state0 is not None
        proj, end = _Transport.apply(alpha, w, r, k, q, qa, qb, cross or return_state, save)
        y, area, a, b = _Read.apply(proj, v, cross, save)
        if not cross and not return_state:
            return join(y), join(area), None

        z, za = _Summary.apply(end, v)
        if not cross:
            return join(y), join(area), (z, za)
        pulled, m = _Transport.apply(alpha, w, r, None, q, qa, qb, True, save)
        if state0 is None:
            s0 = v.new_zeros((bh, p, n))
            o0 = v.new_zeros((bh, p, n, n))
        else:
            s0, o0 = (x.contiguous() for x in state0)
        s, o, st, ot = _Carry.apply(m, z, za, s0, o0)
        # Read the incoming memories and include the wedge between the
        # incoming first-order state and the writes inside this chunk.
        first = torch.bmm(pulled.flatten(1, 2), s.transpose(1, 2))
        y0, a0, b0 = first.split(size, 1)
        pairs = pulled[:, 1].unsqueeze(-1) * pulled[:, 2].unsqueeze(-2)
        base = torch.bmm(pairs.flatten(2), o.flatten(2).transpose(1, 2))
        area = area + base + 0.5 * (a0 * b - b0 * a)
        return join(y + y0), join(area), (st, ot) if return_state else None
