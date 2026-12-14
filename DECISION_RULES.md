# Evaluation protocol for the memory experiments

Sections 1–4 summarize the preregistered rules for the three tests.
Section 5 records each test’s configuration before training begins.
No training configuration has been registered for this series.

## 1. Questions

The three tests study byte prediction, recall at a fixed state size, and
classification of path-dependent sequences. The [value-side implementation](src/value_side.py)
and [decision calculations](src/verdict.py) cover the first test.

## 2. Shared controls

- Use the same optimizer, schedule, data order and learning-rate grid across
  models. Compare three seeds per model at its selected learning rate.
- Match parameter counts within 1%. Test 2 also controls recurrent-state size.
- Check neutral-setting equivalence and sequential versus chunked outputs
  in FP64 for every new model.
- Run tests in order. Register configurations before training, estimate costs
  and obtain approval for any budget increase. Report protocol blockers.

## 3. Decision thresholds

| Test | Evidence required |
| --- | --- |
| 1. Language modeling | At both model scales, the validation-selected variant among A1–A3 improves on A0 by at least 0.02 test bits per byte and more than two pooled seed standard deviations. Signed area is reported separately. |
| 2. State efficiency | B1 beats B2 by more than two pooled seed standard deviations at two or more MQAR loads, or on S5 at 4× the training length. Beating B0 alone is insufficient. |
| 3. Path-dependent data | C1 beats C0 by more than two pooled seed standard deviations on a majority of datasets. On a majority it must also be within one pooled seed standard deviation of C2 or better. |

## 4. Operational definitions

**4.1 Seed standard deviation.** For a comparison of arm X against arm Y, each
at its best lr with 3 seeds: `s = sqrt((s_X² + s_Y²) / 2)`, where `s_X`, `s_Y`
are sample standard deviations (n − 1 denominator) over the 3 seeds. "X beats
Y by more than k seed standard deviations" means the difference of the 3-seed
means is in X's favour and exceeds `k · s`. "X is within 1 seed standard
deviation of Y or better" means X's mean is no worse than Y's mean by more
than `s`.

**4.2 Best lr.** Per arm and per task: the lr in the shared grid with the best
mean selection metric over the seeds run at that lr. An lr at which any seed
of that arm produced a non-finite loss is not eligible. If no lr is eligible
the arm is reported as failed and cannot count as beating another arm.

**4.3 Which weights.** Final-step weights only. No early stopping and no
best-checkpoint selection.

**4.4 Parameter matching.** Each test has one reference arm whose
configuration is left untouched. Every other arm is brought within 1% of the
reference parameter count by changing only its feed-forward hidden width.
Test 1: reference = A0 (existing config). Tests 2 and 3: reference = the arm
with the largest count at the default feed-forward width; the others are
widened to it.

**4.5 Failed runs.** Infrastructure failures (out of memory, crash,
pre-emption) are resumed or rerun with the identical configuration and seed.
Divergence (non-finite loss) is a result, handled by 4.2. Every launch is
listed in the final report either way.

**4.6 Test 1.**
- Baseline A0 is the existing `d1-gdn2` arm (GDN2 transition, degree-1 state,
  default block). Here `z_t` denotes the write-gated value passed to the scan.
- `rho_t = sigmoid(W x_t + b)` has one output per value channel per head. `W`
  is initialised to zero. `b_j = logit(1 − 1/τ_j)` with `τ_j` log-spaced from
  10 to 10⁴ across the value channels of a head, identical in every head and
  block. `g` is initialised to zero.
- A1: `c_t = rho_t ⊙ c_{t−1} + (1 − rho_t) ⊙ z_t`, `c_0 = 0`; write value
  `z_t − g ⊙ c_{t−1}`. A2: `S_t = (I − k_t e_tᵀ) D_t S_{t−1} Diag(rho_t) +
  k_t z_tᵀ`. A3: both, one shared `rho_t`.
- Metric for the verdict: enwik8 bits per byte on the held-out test split
  (bytes 95,000,000–99,999,999), every non-overlapping window of the training
  length, each window scored from an empty state. The lr and the "best of
  A1–A3" are selected on the validation split (bytes 90,000,000–94,999,999)
  scored the same way; lower is better.
- "Beats A0 by at least 0.02 bpb and by more than 2 seed standard
  deviations": `mean(A0) − mean(best arm) ≥ 0.02` and `> 2s` on the test
  split, with `s` from 4.1.
- (a) is the existing LM configuration (A0 has 2,644,000 parameters). (b) is a
  single configuration with at least 26,440,000 parameters for A0, fixed in
  section 5 before any Test 1 run. The verdict needs both.
- (c) is the per-position signed-area task. It is reported (R² at the
  training length and at 2×, 4×, 8× under both increment laws) and plays no
  part in the Test 1 verdict.

**4.7 Test 2.**
- Recurrent-state size is the number of independent floats carried between
  tokens per layer: `H·P·n` for a degree-1 state and `H·P·(n + n(n−1)/2)` for
  the second-order block (Ω is antisymmetric). B2's key dimension is the
  smallest integer for which its state is at least B1's.
- MQAR: the list of pair counts is fixed in section 5 before any Test 2 run
  and must extend until B0's 3-seed mean accuracy is below 0.5. Accuracy is
  exact match over query positions at the training length. Only pair counts
  in that list count toward "two or more pair counts".
- S5: accuracy over all positions, trained at length L, evaluated at L, 2L,
  4L, 8L; the verdict uses 4L.

**4.8 Test 3.**
- "Majority" means strictly more than half of the datasets in the list fixed
  in section 5 before any Test 3 run. The list and its splits are verified
  against the Log-NCDE paper first.
- Metric: test-split accuracy for classification datasets; the lead-lag
  task's metric is fixed in section 5 with the task.
- Baselines are reproduced locally; published numbers are not used.

## 5. Run configurations

The run log is append-only. Each test records its budget, learning-rate grid,
step count, batch size, model dimensions, parameter counts, recurrent-state
size and estimated compute cost before the first training run.
