# From the recurrence to the GPU kernels

For one head, let `n` be the key dimension and `P` the number of value
channels. Each channel carries a vector `s` and a skew-symmetric matrix
`Ω`. The code stores these as `[P, n]` and `[P, n, n]` and folds the head
axis into the batch. With `a ∧ b = abᵀ − baᵀ`, a single token updates one
channel as follows.

```text
b  = z[p] k
u  = G s
s' = u + b
Ω' = G Ω Gᵀ + ½ (u ∧ b)

y₁[p] = qᵀ s'
y₂[p] = qₐᵀ Ω' qᵦ
```

Two queries are necessary because `qᵀ Ω q = 0`. With identity transitions,
unit writes, and two-dimensional keys, `Ω[0,1]` equals the signed area of
the path. [The demo](../scripts/demo.py) checks this against a direct sum of
cross products.

The state has `P(n + n(n−1)/2)` independent scalars per head. The implementation
stores the full matrix for direct indexing. For `n = 16` and `P = 32`, that is
8,704 stored floats per head, compared with 512 for the first-order state.
The recurrent state size is independent of sequence length. Training also
requires activations and backward scratch space.

## Factored transitions

[Transition](../src/transitions.py) constructs `G = (I + wrᵀ) diag(α)`.
[Step2Mixer](../src/block.py) applies any write gate to the value before the scan.

| Family | w | r | Write z |
| --- | --- | --- | --- |
| `mamba2` | 0 | 0 | v |
| `gdn` | −βk | k | v |
| `gdn2` | −k | b ⊙ k | write_gate ⊙ v |

Here `b` in the GDN2 row is the erase gate. To update the matrix, first
apply the diagonal decay on both axes to form `M = (ααᵀ) ⊙ Ω`. Expanding
the rank-one factors yields

```text
G Ω Gᵀ = M + (M r) ∧ w + w (rᵀ M r) wᵀ
       = M + (M r) ∧ w.
```

The last term vanishes by skew symmetry. This reduces the per-channel
update from cubic to quadratic work in the key dimension. The identity
`G(a ∧ b)Gᵀ = (Ga) ∧ (Gb)` is what lets a chunk act on a previous state
without reconstructing its individual writes.

## Chunk boundaries

A chunk is summarized by its transition product `T` and the state `(a, A)`
obtained by starting at zero. Applied to an arbitrary incoming state it gives

```text
s_out = T s_in + a
Ω_out = T Ω_in Tᵀ + A + ½ (T s_in) ∧ a.
```

[The chunked implementation](../src/scan.py) runs three phases.

1. Compute per-chunk summaries in parallel. Save transformed queries
   `Tⱼᵀ qⱼ` and local readouts for each prefix within a chunk.
2. Apply the summaries in sequence at chunk boundaries. Project dense
   matrix products back to the skew-symmetric subspace with `(Ω − Ωᵀ)/2`.
3. Contract the transformed queries with the incoming states and add the
   local and cross terms. The forward readout avoids storing a full area
   matrix for every token.

The chunked, fused, and matrix implementations require sequence lengths
divisible by the chunk size. The sequential reference accepts arbitrary
positive lengths.

## GPU trade-offs

The [Triton backend](../src/fused.py) specializes the first phase for CUDA
with `key_dim = 16`. Each program handles one batch-head, one chunk, and
a tile of value channels. During backward, a replay kernel reconstructs
intermediate states. The adjoint traverses the chunk in reverse, then
PyTorch sums partial gradients across value tiles. Splitting the replay
batch limits peak scratch allocation. CPU and other key dimensions fall
back to the PyTorch loop.

The [matrix backend](../src/matmul_scan.py) forms the decay between each
write and later query inside a chunk. It masks future entries **before**
exponentiation to avoid overflow in unused entries. For rank-one transitions,
a unit lower-triangular system propagates the effects of earlier updates.
The same solve handles the within-chunk writes and the incoming state.
Intermediate pairwise tensors grow quadratically with chunk length.

[Algebra tests](../tests/test_algebra.py) compare factored and dense updates.
[Scan tests](../tests/test_scan.py), [matrix tests](../tests/test_matmul_scan.py)
and [Triton tests](../tests/test_fused.py) cover outputs, carried states,
and derivatives.
