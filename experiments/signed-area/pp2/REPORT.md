# Signed-area length transfer

Each model predicts the signed area of a two-dimensional random walk. Scores use the final position of held-out sequences.

## Per-position supervision, 20,000 steps, L = 128

Each model uses the learning rate with the highest mean final R² at the training length. Rates with missing training scores are excluded. If seed counts differ, the largest group takes priority. Ties favor the lower rate. A dash indicates missing data.

### Brownian increments

The increment standard deviation is 1/√L. Each column reports the mean final R².

| Model | LR | Seeds | Parameters | r2@128 | r2@256 | r2@512 | r2@1024 |
|---|---|---|---|---|---|---|---|
| step2-gdn2 | 0.0003 | 3 | 332057 | +0.999 | +0.998 | +0.993 | +0.979 |
| step2-mamba2 | 0.0003 | 3 | 323217 | +0.999 | +0.999 | +0.997 | +0.991 |
| d1-gdn2 | 0.0003 | 3 | 266257 | +0.995 | +0.840 | -0.411 | -0.858 |
| d1-mamba2 | 0.0003 | 3 | 257417 | +0.634 | +0.551 | -0.424 | -0.337 |
| attn | 0.0003 | 3 | 264065 | +0.966 | +0.128 | -0.003 | -0.019 |

### Fixed increment scale

The standard deviation stays at 1/√128. The selected learning rates are unchanged.

| Model | LR | Seeds | Parameters | r2ss@256 | r2ss@512 | r2ss@1024 |
|---|---|---|---|---|---|---|
| step2-gdn2 | 0.0003 | 3 | 332057 | +0.997 | +0.955 | +0.713 |
| step2-mamba2 | 0.0003 | 3 | 323217 | +0.996 | +0.949 | +0.677 |
| d1-gdn2 | 0.0003 | 3 | 266257 | +0.825 | +0.231 | +0.053 |
| d1-mamba2 | 0.0003 | 3 | 257417 | +0.486 | +0.098 | +0.038 |
| attn | 0.0003 | 3 | 264065 | +0.199 | +0.008 | -0.015 |

### Per-seed results

The last column gives the first logged step with R² > 0.5 at L = 128.

| Model | Seed | LR | r2@128 | r2@256 | r2@512 | r2@1024 | First crossing |
|---|---|---|---|---|---|---|---|
| step2-gdn2 | 0 | 0.0003 | +0.999 | +0.998 | +0.989 | +0.966 | 500 |
| step2-gdn2 | 1 | 0.0003 | +0.999 | +0.999 | +0.998 | +0.993 | 500 |
| step2-gdn2 | 2 | 0.0003 | +0.999 | +0.998 | +0.993 | +0.977 | 1000 |
| step2-gdn2 | 0 | 0.001 | +0.999 | +0.996 | +0.982 | +0.941 | 500 |
| step2-gdn2 | 1 | 0.001 | +1.000 | +1.000 | +0.999 | +0.998 | 500 |
| step2-gdn2 | 2 | 0.001 | +0.999 | +0.998 | +0.994 | +0.981 | 500 |
| step2-mamba2 | 0 | 0.0003 | +0.999 | +0.999 | +0.996 | +0.987 | 500 |
| step2-mamba2 | 1 | 0.0003 | +0.999 | +1.000 | +0.999 | +0.998 | 500 |
| step2-mamba2 | 2 | 0.0003 | +0.999 | +0.998 | +0.995 | +0.987 | 1000 |
| step2-mamba2 | 0 | 0.001 | +0.999 | +0.999 | +0.995 | +0.984 | 1500 |
| step2-mamba2 | 1 | 0.001 | +0.999 | +0.999 | +0.998 | +0.995 | 500 |
| step2-mamba2 | 2 | 0.001 | +0.999 | +0.998 | +0.995 | +0.986 | 1500 |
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
| attn | 0 | 0.0003 | +0.988 | +0.171 | +0.006 | -0.014 | 2000 |
| attn | 1 | 0.0003 | +0.993 | +0.223 | +0.008 | -0.009 | 2000 |
| attn | 2 | 0.0003 | +0.916 | -0.011 | -0.022 | -0.034 | 14000 |
| attn | 0 | 0.001 | -0.001 | -0.003 | -0.002 | -0.007 | never |
| attn | 1 | 0.001 | +0.995 | +0.225 | -0.006 | -0.009 | 1500 |
| attn | 2 | 0.001 | -0.001 | -0.003 | -0.002 | -0.008 | never |

Source data include [run summaries](results.csv) and [training curves](logs/).
Additional evaluations are in [probe.csv](probe.csv).
