# Experiment archive

These are recorded runs. The CSV and JSONL files contain measurements,
and the signed-area reports can be rebuilt without checkpoints. New runs
write to ignored `results*` directories. Use a different output directory
when changing the model or schedule because some settings share a filename.

## Signed area

The [pp2 grid](signed-area/pp2/REPORT.md) used five models, three seeds,
two learning rates, 20,000 training steps, and a target at each position.
The [pp grid](signed-area/pp/REPORT.md) used a shared normalization layer and
a zero-initialized second-order gate. The pp2 grid normalized the two readouts
separately and initialized the gate to 0.02.

The scale of the increments matters. With Brownian scaling, the step-2 GDN2
model scored 0.979 R² at length 1,024. With the increment scale fixed at the
training value, it scored 0.713. The first case samples a fixed interval
more finely. The second extends the walk.

Rebuild the tables from the repository root with

```bash
python -m src.report experiments/signed-area/pp
python -m src.report experiments/signed-area/pp2
```

Both grids used an earlier block that predates the current GDN2 erase and
write gates, short convolution, output gate, and query normalization. To inspect the equivalent schedule for the
current code, run

```bash
python scripts/launch_grid.py --preset pp2 --dry-run --out results_pp2_new
```

Removing `--dry-run` starts the 30-run GPU grid. The launcher resumes from
checkpoints, skips completed runs, and generates a report. For saved final
weights, `python scripts/probe_eval.py results_pp2_new` scores both scaling laws.

Other experiments include the [pilot](signed-area/pilot/), [final-position
supervision](signed-area/final-only/), and [value-pair states](signed-area/value-wedge/).

## Associative recall

Multi-query associative recall (MQAR) stores key-value pairs and queries
them after intervening distractors. The metric is exact-match accuracy
at query positions. The [eight-pair pilot](lm-pilot/results_mqar/results.csv)
saturated for all recurrent models. The [capacity sweep](mqar/ladder/)
increases the number of stored pairs. The `v2` tasks hold the query count
at 16 to separate memory load from supervision density.

[Transported reads](../src/effective.py) measure how later transitions
alter an earlier write before a query reads it. In one paired 256-pair
experiment, training continued from a shared checkpoint at step 14,000.
At step 50,000 the first-order control scored 0.631 at length 1,024.
The three completed auxiliary-loss variants scored 0.590, 0.613 and 0.562.
These are [single-seed comparisons](mqar/reads/results.csv). The
[read coefficients](mqar/reads/effective_read/), [state spectra](mqar/reads/state_rank/)
and [capacity curves](mqar/reads/capacity/) are available for inspection.

Additional diagnostics cover [initialization](mqar/initialization/),
[intermediate loads](mqar/midprobe/), and [cloud runs](mqar/cloud/).

## Running other tasks

```bash
python scripts/run_lm.py --task mqar32 --arms d1-gdn2 step2-gdn2 attn --out results_mqar32
python scripts/run_lm.py --task enwik8 --arms d1-gdn2 step2-gdn2 --out results_enwik8
python scripts/run_ts.py --datasets two_patterns --seeds 0 --out results_ts
```

MQAR uses synthetic data. The other commands read `data/` or the directory
named by `STEP2_DATA_DIR`.

- **Byte modeling** uses the uncompressed 100,000,000-byte file `enwik8`.
  In the [single-seed pilot](lm-pilot/results_enwik8/results.csv), step-2
  GDN2 scored 1.611 bits per byte at context 512, compared with 1.606
  for first-order GDN2 and 1.581 for attention. Lower is better.
- **Time-series classification** reads `CharacterTrajectories.zip` and
  `TwoPatterns.zip` with numeric, untimestamped `*_TRAIN.ts` and `*_TEST.ts`
  splits. The loader standardizes channels on the training observations
  before padding. The [archived runs](time-series/results.csv) used the
  original external loader. Compare final accuracy using `final_acc`.
  The best-epoch column uses the test split for selection.

## GPU benchmarks

The [step-2 benchmark](benchmarks/step2-rtx2080ti.jsonl) records 20 timings
per backend and the PyTorch peak allocation. Separate experiments cover
[degree-one training on the RTX 2080 Ti](benchmarks/degree1-rtx2080ti.jsonl)
and [overwrite models on an A100](benchmarks/overwrite-a100.jsonl).
Those runs include optimizer updates and use different model dimensions.
