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

## Signed areas without backward replay

`Step2Config(scan_impl="auto")` and `scan(..., impl="auto")` are the defaults.
Selection happens on each call using the projected tensors, so the same
model can move between devices. GDN and GDN2 with `use_degree2=True` and
`deg2_mode="lambda2k"` use [the no-replay kernels](../src/no_replay.py)
when Triton is available and the scan tensors and optional carry are FP32
on the same CUDA device, with 16 keys and 32 value channels per head.
Projections can run under autocast. Use the repository's FP32 precision
settings for the two batched matrix products.

For other inputs, automatic selection preserves the previous backend.

| Entry point | Fallback for full chunks |
| --- | --- |
| Direct scan, general mixer, standard signed-area training | `chunked` |
| Language-model and time-series training, signed-area `pp2` preset | `fused` with its PyTorch fallback |
| Other second-order readouts | Their own implementations using the entry point's fallback |

For partial chunks unsupported by the tiled fallback, automatic selection
uses the sequential reference. Override the fallback with `scan_fallback`
on the config or `fallback` on the scan. Explicit backend choices bypass
automatic selection. In particular, explicit `no_replay` retains its
sequential fallback for unsupported signed-area inputs. Errors from a
selected kernel propagate. The optimized path supplies first-order training
gradients and handles its own activation storage. Checkpoint and compile
flags for the eager scan apply only when that scan runs.

For each local query at position `t`, transport each earlier key through
the transitions after its write. This is shared across value channels.
Project the resulting keys onto `q`, `qa` and `qb`. For each value channel,
call the last two projections times the written value `a_i` and `b_i`.
The area is half the sum of `a_i b_j − b_i a_j` for `i < j ≤ t`.
Its derivative with respect to `a_i` is half the difference between later
and earlier sums of `b`. The derivative for `b_i` swaps the roles and sign.
Two saved totals and a running prefix suffice for the backward sweep.
The transition gradients use a packed lower triangle of transported keys.

For a single independent sequence up to 38 tokens that fits in the requested
chunk, the mixer skips boundary work entirely. To see the final state or
continue another sequence segment, call the scan directly. For example, with
`xs = (log_alpha, w, r, k, v, q, qa, qb)` in folded-head layout, use

```python
from src.scan import scan

left = tuple(x[:, :split] for x in xs)
right = tuple(x[:, split:] for x in xs)
y1, a1, carry = scan(*left)
y2, a2, final = scan(*right, state0=carry)
```

The carry contains both the first-order vectors and the antisymmetric
area matrices. Pass both tensors through without detaching to differentiate
across the split. This example splits already-projected inputs. A separate
causal convolution, if enabled, also needs its input history when streaming.

For longer sequences, each tile has at most 32 tokens. A smaller requested
chunk is respected. The last tile is padded with identity transitions and
zero writes, preserving the final state. The kernels transport an identity
basis for the prefix query maps, summarize the final writes, and apply the
boundary equations above. The reverse boundary kernel accumulates gradients
from both the outputs and the next boundary. Cross terms in the area read
include ordered pairs straddling different chunks.

Local work and saved key storage are quadratic in tile length. With that
length bounded, total work and training storage are linear in sequence
length. Streaming inference can keep just the current state between calls.
[Tests](../tests/test_no_replay.py) check the FP64 recurrence, a terminal-only
loss, gradients through a streaming split, padding, and mixed precision.
