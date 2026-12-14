"""Allocation-aware key geometry for grade-1 GDN2.

The finite-dimensional key space K is a scarce memory-address resource:
arbitrary writes cannot occupy independent directions, so some superposition
is unavoidable. Rather than forcing every key orthogonal, the auxiliary
objective trains the address Gram to track value confusability:

    redundant memories  ->  shared address capacity
    distinct memories   ->  separated address capacity

Allocation-aware GDN2 therefore learns a low-dimensional address code whose
geometry approximates the task-relevant confusability of memory contents.
Value representations are stop-gradient targets; only the key allocator
(W_K) is shaped by this loss. The GDN2 recurrence and mixer output are
unchanged.

Address overlap (sign-invariant, because GDN2 erase is line-like on K):

    a_ij = (k_i · k_j)^2

Safe content overlap (sign-sensitive; v and -v are not substitutes):

    c_ij = relu(cos(stopgrad(v_i), stopgrad(v_j)))^2

The optimization target is the collision score over strict causal pairs
i > j inside fixed training chunks — not a full-sequence Gram:

    L = E[ a_ij (1 - c_ij) ]

This only pushes keys apart when content differs. It does not pull keys
together because values happen to look similar (that force collapsed
later-block address space before MQAR ignition). Sharing an address for
redundant content is allowed, not required.

Implementation: one batched Gram per call over [B, H, NCH, C, C] with a
multiplicative causal/validity mask (the ragged tail chunk is zero-padded
and masked). No Python loop over chunks and no boolean gather — the loop
version cost ~45% of a d1 train step in kernel launches plus a sort-based
index backward, and the data-dependent `nonzero` broke torch.compile
graphs. Same pair set and same per-pair terms as the loop, so the loss and
stats agree to summation-order rounding.
"""
import torch
import torch.nn.functional as F


def allocation_geometry_loss(k, v, chunk, eps=1e-6, target="confusability",
                             form="collision"):
    """Pairwise collision loss over within-chunk strict causal pairs.

    k: [B, L, H, n], already normalized by Step2Mixer
    v: [B, L, H, P], post GDN2 write gate
    form: "collision" (default) or "mse" — see module docstring.
    target: "confusability" (c_ij as above) or "zero" — the orthogonality
        ablation: c_ij := 0, so L = E[a_ij] and every key pair is pushed
        apart. Separates "don't collide distinct content" from "decorrelate".

    Returns:
        loss: scalar tensor with gradient only through k
        stats: dict[str, detached scalar tensor]
    """
    if chunk < 2:
        raise ValueError(f"allocation chunk must be >= 2, got {chunk}")
    if target not in ("confusability", "zero"):
        raise ValueError(f"unknown allocation target {target!r}")
    if form not in ("collision", "mse"):
        raise ValueError(f"unknown allocation form {form!r}")
    B, L, H, n = k.shape
    P = v.shape[-1]
    zero = k.new_zeros(())
    empty = {
        "alloc_key_overlap": zero.detach(),
        "alloc_safe_overlap": zero.detach(),
        "alloc_collision": zero.detach(),
        "alloc_fragmentation": zero.detach(),
        "alloc_loss": zero.detach(),
    }
    if L < 2:
        return zero, empty

    C = min(chunk, L)
    NCH = -(-L // C)
    pad = NCH * C - L
    vhat = v.detach()
    vhat = vhat / (vhat.norm(dim=-1, keepdim=True) + eps)
    if pad:
        k = F.pad(k, (0, 0, 0, 0, 0, pad))          # zero keys -> a_ij = 0
        vhat = F.pad(vhat, (0, 0, 0, 0, 0, pad))    # zero values -> c_ij = 0
    kc = k.view(B, NCH, C, H, n).permute(0, 3, 1, 2, 4)      # [B, H, NCH, C, n]
    vc = vhat.view(B, NCH, C, H, P).permute(0, 3, 1, 2, 4)   # [B, H, NCH, C, P]
    addr = torch.matmul(kc, kc.transpose(-1, -2)).square()
    if target == "zero":
        safe = torch.zeros_like(addr)
    else:
        safe = torch.matmul(vc, vc.transpose(-1, -2)).clamp_min(0).square()

    # strict causal pairs (i > j) between positions that exist in the sequence
    pos = torch.arange(NCH * C, device=k.device).view(NCH, C)
    valid = pos < L                                             # [NCH, C]
    causal = torch.ones(C, C, dtype=torch.bool, device=k.device).tril(-1)
    mask = (causal[None] & valid[:, :, None] & valid[:, None, :]).to(k.dtype)
    # pair count from shapes alone (host-side int: no device sync, no
    # graph break under torch.compile): NCH-1 full chunks + the tail
    tail = L - (NCH - 1) * C
    n_pairs = ((NCH - 1) * C * (C - 1) // 2 + tail * (tail - 1) // 2) * B * H
    if n_pairs == 0:
        return zero, empty

    def msum(t):
        return (t * mask).sum()

    if form == "mse":                       # original: E[(a - c)^2]
        loss = msum((addr - safe).square()) / n_pairs
    else:                                   # collision: E[a (1 - c)]
        loss = msum(addr * (1 - safe)) / n_pairs
    addr_d, safe_d = addr.detach(), safe.detach()
    stats = {
        "alloc_key_overlap": msum(addr_d) / n_pairs,
        "alloc_safe_overlap": msum(safe_d) / n_pairs,
        "alloc_collision": msum(addr_d * (1 - safe_d)) / n_pairs,
        "alloc_fragmentation": msum((1 - addr_d) * safe_d) / n_pairs,
        "alloc_loss": loss.detach(),
    }
    return loss, stats


def readside_harm_loss(q, k, v, chunk, query_offset=0, eps=1e-6,
                       write_weight=True, relative=False):
    """Read-side allocation ("harm") loss.

    What interferes at read time is the retrieval matrix R_ij = q_i . k_j,
    not the address Gram k_i . k_j.  For every stored pair i take the query
    covector q_i the model itself would emit (its q projection, taken
    `query_offset` positions before the write -- 0: same position; 1: the
    previous token, which in MQAR is the key token) and penalize its overlap
    with every OTHER write address k_j whose content differs:

        L_harm = mean_{i != j}  w_ij * (1 - c_ij) * (q_i . k_j)^2

    c_ij = relu(cos(v_i, v_j))^2 (stop-grad) is the safe-overlap weight, so
    same-content collisions are simply not penalized (free to exploit, not
    rewarded); w_ij = |v_j| / max|v| (stop-grad, `write_weight`) so a
    position whose write gate is closed cannot be "harmful".  R_ii is left
    to the task loss.  Gradient flows into q and k (both sides of the read);
    values are targets only.  Because q and k are unit vectors the loss
    cannot be satisfied by shrinking either.

    Pairs are taken within fixed chunks, both directions (a later write
    interferes with an earlier pair's read just as much).

    q, k: [B, L, H, n] unit-normalized;  v: [B, L, H, P] post write gate
    (so |v_j| already is the effective write amplitude |gamma_j| |v_raw|).
    relative=True uses (R_ij / (|R_ii| + eps))^2 instead of R_ij^2 -- the
    scale-escape guard when q/k are not unit-normalized.

    Stats (for the scale-escape check): alloc_self_abs = E|R_ii|,
    alloc_harm_abs = E|R_ij| over harmful pairs (write-weighted),
    alloc_harm_ratio = the latter over the former; alloc_safe_read =
    E R_ij^2 over compatible pairs (should be free to stay high).
    Returns (loss, stats) like allocation_geometry_loss.
    """
    if chunk < 2:
        raise ValueError(f"allocation chunk must be >= 2, got {chunk}")
    if query_offset < 0:
        raise ValueError("query_offset must be >= 0")
    B, L, H, n = k.shape
    P = v.shape[-1]
    zero = k.new_zeros(())
    empty = {"alloc_harm": zero.detach(), "alloc_self_read": zero.detach(),
             "alloc_safe_read": zero.detach(), "alloc_loss": zero.detach()}
    if L < 2 or L <= query_offset:
        return zero, empty
    # q_i := q at position i - offset (aligned with the write at i)
    if query_offset:
        q = torch.cat([q.new_zeros(B, query_offset, H, n), q[:, :-query_offset]], 1)
    vd = v.detach()
    vhat = vd / (vd.norm(dim=-1, keepdim=True) + eps)
    C = min(chunk, L)
    NCH = -(-L // C)
    pad = NCH * C - L
    if pad:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        vhat = F.pad(vhat, (0, 0, 0, 0, 0, pad))
        vd = F.pad(vd, (0, 0, 0, 0, 0, pad))
    qc = q.view(B, NCH, C, H, n).permute(0, 3, 1, 2, 4)      # [B,H,NCH,C,n]
    kc = k.view(B, NCH, C, H, n).permute(0, 3, 1, 2, 4)
    vc = vhat.view(B, NCH, C, H, P).permute(0, 3, 1, 2, 4)
    R = torch.matmul(qc, kc.transpose(-1, -2))                 # [B,H,NCH,C(i),C(j)]
    safe = torch.matmul(vc, vc.transpose(-1, -2)).clamp_min(0).square()
    pos = torch.arange(NCH * C, device=k.device).view(NCH, C)
    valid_i = (pos < L) & (pos >= query_offset)                 # i needs a query
    valid_j = pos < L
    off = ~torch.eye(C, dtype=torch.bool, device=k.device)
    mask = (off[None] & valid_i[:, :, None] & valid_j[:, None, :]).to(k.dtype)
    if write_weight:
        mag = vd.norm(dim=-1).view(B, NCH, C, H).permute(0, 3, 1, 2)     # [B,H,NCH,C]
        wj = mag / mag.amax(dim=(-1, -2), keepdim=True).clamp_min(eps)
        mask = mask * wj[..., None, :]                          # weight by write j
    harm = (1 - safe)
    n_pairs = mask.sum().clamp_min(1.0)
    diag = torch.eye(C, dtype=torch.bool, device=k.device)
    R_ii = torch.diagonal(R, dim1=-2, dim2=-1)                  # [B,H,NCH,C]
    if relative:
        Rn = R / (R_ii.abs().unsqueeze(-1) + eps)
        loss = ((Rn.square() * harm) * mask).sum() / n_pairs
    else:
        loss = ((R.square() * harm) * mask).sum() / n_pairs
    Rd = R.detach()
    self_mask = (diag[None] & valid_i[:, :, None]).to(k.dtype)
    self_abs = ((Rd.abs() * self_mask).sum() / self_mask.sum().clamp_min(1.0) / (B * H))
    hm = (harm * mask).detach()
    harm_abs = (Rd.abs() * hm).sum() / hm.sum().clamp_min(eps)
    stats = {
        "alloc_harm": ((Rd.square() * harm.detach() * mask).sum() / n_pairs),
        "alloc_self_read": ((Rd * self_mask).sum() / self_mask.sum().clamp_min(1.0) / (B * H)),
        "alloc_self_abs": self_abs,
        "alloc_harm_abs": harm_abs,
        "alloc_harm_ratio": harm_abs / (self_abs + eps),
        "alloc_safe_read": ((Rd.square() * safe.detach() * mask).sum()
                            / (safe.detach() * mask).sum().clamp_min(1e-6)),
        "alloc_loss": loss.detach(),
    }
    return loss, stats
