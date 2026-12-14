# Signed-area length transfer

Each model predicts the signed area of a two-dimensional random walk. Scores use the final position of held-out sequences.

## Per-position supervision, 20,000 steps, L = 128

Each model uses the learning rate with the highest mean final R² at the training length. Rates with missing training scores are excluded. If seed counts differ, the largest group takes priority. Ties favor the lower rate. A dash indicates missing data.

### Brownian increments

The increment standard deviation is 1/√L. Each column reports the mean final R².

| Model | LR | Seeds | Parameters | r2@128 | r2@256 | r2@512 | r2@1024 |
|---|---|---|---|---|---|---|---|
| step2-gdn2 | 0.0003 | 3 | 332057 | +0.999 | +0.998 | +0.993 | +0.977 |
| step2-mamba2 | 0.0003 | 3 | 323217 | +0.999 | +0.998 | +0.995 | +0.983 |
| d1-gdn2 | 0.0003 | 3 | 266257 | +0.995 | +0.840 | -0.411 | -0.858 |
| d1-mamba2 | 0.0003 | 3 | 257417 | +0.634 | +0.551 | -0.424 | -0.337 |
| attn | 0.0003 | 3 | 264065 | +0.949 | +0.088 | +0.010 | -0.013 |

### Fixed increment scale

The standard deviation stays at 1/√128. The selected learning rates are unchanged.

| Model | LR | Seeds | Parameters | r2ss@256 | r2ss@512 | r2ss@1024 |
|---|---|---|---|---|---|---|
| step2-gdn2 | 0.0003 | 3 | 332057 | +0.995 | +0.939 | +0.677 |
| step2-mamba2 | 0.0003 | 3 | 323217 | +0.997 | +0.914 | +0.603 |
| d1-gdn2 | 0.0003 | 3 | 266257 | +0.825 | +0.231 | +0.053 |
| d1-mamba2 | 0.0003 | 3 | 257417 | +0.486 | +0.098 | +0.038 |
| attn | 0.0003 | 3 | 264065 | +0.117 | +0.013 | -0.007 |

### Per-seed results

The last column gives the first logged step with R² > 0.5 at L = 128.

| Model | Seed | LR | r2@128 | r2@256 | r2@512 | r2@1024 | First crossing |
|---|---|---|---|---|---|---|---|
| step2-gdn2 | 0 | 0.0003 | +0.999 | +0.997 | +0.989 | +0.961 | 500 |
| step2-gdn2 | 1 | 0.0003 | +0.999 | +0.999 | +0.996 | +0.989 | 500 |
| step2-gdn2 | 2 | 0.0003 | +0.999 | +0.998 | +0.994 | +0.982 | 500 |
| step2-gdn2 | 0 | 0.001 | — | +0.994 | +0.783 | +0.379 | — |
| step2-gdn2 | 1 | 0.001 | — | +0.993 | +0.943 | +0.574 | — |
| step2-gdn2 | 2 | 0.001 | +0.999 | +0.998 | +0.995 | +0.985 | 500 |
| step2-mamba2 | 0 | 0.0003 | +0.999 | +0.997 | +0.989 | +0.961 | 1000 |
| step2-mamba2 | 1 | 0.0003 | +0.999 | +0.999 | +0.998 | +0.994 | 500 |
| step2-mamba2 | 2 | 0.0003 | +0.999 | +0.999 | +0.998 | +0.995 | 1000 |
| step2-mamba2 | 0 | 0.001 | +0.998 | +0.997 | +0.985 | +0.947 | 500 |
| step2-mamba2 | 1 | 0.001 | +0.974 | -2.816 | -23.785 | -15.876 | 16500 |
| step2-mamba2 | 2 | 0.001 | +0.987 | +0.953 | -3.286 | -4.525 | 16500 |
| d1-gdn2 | 0 | 0.0003 | +0.996 | +0.725 | -2.095 | -2.722 | 3000 |
| d1-gdn2 | 1 | 0.0003 | +0.991 | +0.833 | +0.387 | +0.191 | 2500 |
| d1-gdn2 | 2 | 0.0003 | +0.999 | +0.963 | +0.475 | -0.044 | 2500 |
| d1-gdn2 | 0 | 0.001 | -0.001 | -0.003 | -0.002 | -0.007 | never |
| d1-gdn2 | 1 | 0.001 | +0.945 | +0.854 | +0.551 | +0.351 | 8500 |
| d1-gdn2 | 2 | 0.001 | -0.001 | -0.003 | -0.002 | -0.008 | never |
| d1-mamba2 | 0 | 0.0003 | +0.906 | +0.743 | -1.574 | -0.879 | 16500 |
| d1-mamba2 | 1 | 0.0003 | -0.002 | -0.002 | -0.001 | -0.009 | never |
| d1-mamba2 | 2 | 0.0003 | +0.996 | +0.912 | +0.304 | -0.122 | 7500 |
| d1-mamba2 | 0 | 0.001 | -0.001 | -0.003 | -0.002 | -0.007 | never |
| d1-mamba2 | 1 | 0.001 | -0.001 | -0.002 | -0.001 | -0.009 | never |
| d1-mamba2 | 2 | 0.001 | -0.000 | -0.003 | -0.003 | -0.006 | never |
| attn | 0 | 0.0003 | +0.991 | +0.141 | +0.008 | -0.012 | 2000 |
| attn | 1 | 0.0003 | +0.992 | +0.099 | +0.003 | -0.011 | 2000 |
| attn | 2 | 0.0003 | +0.864 | +0.023 | +0.021 | -0.016 | 14500 |
| attn | 0 | 0.001 | -0.001 | -0.003 | -0.002 | -0.007 | never |
| attn | 1 | 0.001 | +0.993 | +0.124 | +0.008 | -0.009 | 2500 |
| attn | 2 | 0.001 | -0.001 | -0.003 | -0.002 | -0.008 | never |

Source data include [run summaries](results.csv) and [training curves](logs/).
Additional evaluations are in [probe.csv](probe.csv).
