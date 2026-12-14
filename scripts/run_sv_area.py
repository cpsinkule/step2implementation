"""Compare value-pair and overwrite readouts on the running signed-area task."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import completed_runs, run_cell

# Pairwise state scales with the square of head_dim. Halving head_dim
# while doubling n_heads preserves the width of the first-order readout.
BASE = dict(gate2_init=0.02, split_norms=True, n_heads=8, head_dim=16, scan_impl="fused")
MODELS = {
    "step2v-gdn2-p16": dict(deg2_mode="sym2k"),
    "overwrite-v2-gdn2-control-p16": dict(deg2_mode="overwrite", overwrite_q="learned",
                                          overwrite_b="learned", overwrite_weight="ones"),
    "overwrite-v2-gdn2-p16": dict(deg2_mode="overwrite"),
    "overwrite-v2-gdn2-ones-p16": dict(deg2_mode="overwrite", overwrite_weight="ones"),
    "overwrite-frame-gdn2-p16": dict(deg2_mode="overwrite_frame"),
    "overwrite-frame-gdn2-ones-p16": dict(deg2_mode="overwrite_frame", overwrite_weight="ones"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lrs", type=float, nargs="+", default=[3e-4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", default="results_sv")
    args = ap.parse_args()

    completed = completed_runs(Path(args.out) / "results.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for lr in args.lrs:
        for seed in args.seeds:
            for arm, overrides in MODELS.items():
                if (arm, seed, lr, args.steps, 128, "per_position") in completed:
                    continue
                run_cell(arm, "gdn2", True, seed, lr, args.steps, args.out, device,
                         train_L=128, log_every=500, supervision="per_position",
                         cfg_overrides={**BASE, **overrides})


if __name__ == "__main__":
    main()
