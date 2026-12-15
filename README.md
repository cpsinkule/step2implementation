# Step-2 recurrent memory

A PyTorch implementation of a recurrent sequence mixer that tracks the **order of writes**
using signed areas. It includes a sequential reference, a chunked scan, a matrix formulation,
and Triton kernels for the forward and backward passes.

The simplest example is a walk in the plane. A step east followed by a step north
ends at the same point as a step north followed by a step east. Their signed areas have opposite signs.
This block stores both the running sum and an antisymmetric matrix that records
that difference for every pair of key coordinates.

## Try it on CPU

Use Python 3.10+ on Linux. From the repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/demo.py --device cpu
OMP_NUM_THREADS=2 python -m pytest -q
```

The demo compares three scan implementations against the signed area of every
prefix of a random walk. It uses fixed projections and requires no training or
downloads. CUDA tests run when a compatible GPU and Triton are available.

## GPU performance

On an NVIDIA GeForce RTX 2080 Ti, the fused implementation ran a forward and
backward pass in **18.0 ms** on a two-block GDN2 model. The matrix formulation
used the most memory because it builds pairwise interactions inside each chunk.

| Scan | Median time | Peak allocated memory | Max absolute output difference vs. chunked |
| --- | ---: | ---: | ---: |
| [Chunked PyTorch](src/scan.py) with checkpointing | 395.5 ms | 768 MiB | — |
| [Matrix scan](src/matmul_scan.py) | 53.6 ms | 1,480 MiB | 6.56 × 10⁻⁷ |
| [Fused Triton](src/fused.py) | 18.0 ms | 421 MiB | 4.77 × 10⁻⁷ |

Use a CUDA build of PyTorch with Triton for this benchmark.
All three runs used the same weights and input, FP32, batch size 16, sequence
length 128, and chunks of 64. Each timing includes the loss, backward pass,
and gradient clearing. The benchmark synchronizes CUDA after each iteration
and excludes three warmups. These are single-device measurements for one shape.

```bash
OMP_NUM_THREADS=2 python scripts/demo.py --bench --device cuda --batch 16 --length 128 --iters 20
```

[Raw measurements and environment](experiments/benchmarks/step2-rtx2080ti.jsonl) ·
[Kernel correctness tests](tests/test_fused.py) ·
[Scan derivation](docs/scan.md)

### Training without area replay

By default, `Step2Config()` and `scan(...)` select `no_replay` at runtime
for GDN2 or GDN with the standard signed-area readout, 16 keys and 32
values per head, and FP32 scan inputs on CUDA with Triton. Projections
can use mixed precision. No weights or output shapes change.

The default `"auto"` setting keeps the previous backend for unsupported
inputs. This is `chunked` for the general mixer and `fused` for the language
model and time-series trainers. Partial chunks can use the sequential
reference when the optimized path is unavailable. Explicit settings such
as `Step2Config(scan_impl="chunked")` still select the requested backend.

The standard mixer skips the terminal state for short independent inputs.
For longer sequences the
[new backend](src/no_replay.py) carries both memories and their gradients
across tiles of up to 32 tokens. Partial final tiles are supported.
[Usage and streaming example](docs/scan.md#signed-areas-without-backward-replay).

On the same RTX 2080 Ti, a fresh 128-token, two-block run took **11.28 ms**
and **205 MiB** with `no_replay`, versus **15.71 ms** and **452 MiB** with
the fused baseline tuned to four values per tile and two warps. The
requested chunk size was 64 for both backends. The new backend splits
that into 32-token tiles. Timing includes forward, loss, backward and
gradient clearing, excluding the optimizer.

The following measurements isolate one forward and backward scan with
32 batch-heads and identical input tensors. Both scans use 32-token chunks.
The benchmark compares both outputs and all eight input gradients.

| Tokens | Fused | No replay | No replay peak above inputs |
| ---: | ---: | ---: | ---: |
| 512 | 15.72 ms | 2.36 ms | 145 MiB |
| 1,024 | 36.21 ms | 4.86 ms | 287 MiB |
| 2,048 | 90.61 ms | 9.59 ms | 572 MiB |
| 4,096 | 258.66 ms | 19.02 ms | 1,144 MiB |

Scan timings are medians of 30 CUDA graph runs. Memory is measured
separately in eager mode. The largest absolute difference was 5.73 × 10⁻⁶
or less. Results depend on GPU, shape and software versions.

```bash
export OMP_NUM_THREADS=2 STEP2_FUSED_PB=4 STEP2_FUSED_WARPS=2
python scripts/demo.py --bench --device cuda --batch 16 --length 128 --iters 20
python scripts/bench_no_replay.py --lengths 38 128 256 512 1024 2048 4096
python -m pytest -q tests/test_no_replay.py
```

[Two-block measurements](experiments/benchmarks/no-replay-backbone-rtx2080ti.jsonl) ·
[Scan measurements](experiments/benchmarks/no-replay-scans-rtx2080ti.jsonl)

## Does the extra state help?

In a signed-area experiment, models trained on 128 steps were evaluated on
walks up to eight times longer. Both recurrent models below fit the training
length. Their accuracy separated as the walks got longer.

| Model | Parameters | R² at 128 | R² at 512 | R² at 1,024 |
| --- | ---: | ---: | ---: | ---: |
| GDN2 with step-2 state | 332,057 | 0.999 | 0.993 | 0.979 |
| GDN2 with first-order state | 266,257 | 0.995 | 0.840 | −0.858 |
| Causal attention with RoPE | 264,065 | 0.966 | −0.003 | −0.019 |

Scores are final-position means over three seeds with Brownian scaling.
The [full report](experiments/signed-area/pp2/REPORT.md) includes both transition
families, all learning rates, and a fixed-increment evaluation. The [experiment archive](experiments/README.md#signed-area)
describes how the block used in these runs differs from the current implementation.

Signed area directly matches the additional state, and parameter counts differ.
The [recall, language modeling, and time-series experiments](experiments/README.md)
show mixed results outside that task.

## Reading the implementation

1. [The algebra](src/algebra.py) defines the exterior product and the factored
   update that avoids a dense matrix product at every token.
2. [The scan](src/scan.py) implements the recurrence directly, then splits it
   into independent chunk summaries, a boundary pass, and batched readout.
3. [The Triton kernels](src/fused.py) fuse the inner loop and replay intermediate
   states for the reverse pass. [The matrix scan](src/matmul_scan.py) expresses
   the same computation with triangular solves and batched contractions.
4. [The mixer](src/block.py) connects the scan to learned projections, gates,
   normalization, and the residual stack. [Configuration](src/config.py)
   selects the transition, state, and backend.

## Value-side experiments

This branch adds a running mean of the writes, per-channel state decay, and
a model that shares one gate between the two. The [evaluation protocol](DECISION_RULES.md)
describes the planned comparisons. The [equivalence tests](tests/test_value_side.py)
check neutral settings, gradient agreement and parameter counts.
