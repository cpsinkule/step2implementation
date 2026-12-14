"""UEA/UCR classification suite: CharacterTrajectories + TwoPatterns.

    python scripts/run_ts.py                     # all arms, 3 seeds, 2 lrs
    python scripts/run_ts.py --datasets two_patterns --seeds 0
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train_ts import run_ts_cell, ts_completed
from src.ts_tasks import load_ts_dataset

ARMS = [
    ("step2-gdn2", "gdn2", True),
    ("step2-mamba2", "mamba2", True),
    ("d1-gdn2", "gdn2", False),
    ("d1-mamba2", "mamba2", False),
    ("attn", "attention", False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["character_trajectories", "two_patterns"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4])
    ap.add_argument("--arms", nargs="+", choices=[a for a, _, _ in ARMS])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1]
                                         / "results_ts"))
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    done = ts_completed(Path(args.out) / "results.csv")
    arms = [a for a in ARMS if args.arms is None or a[0] in args.arms]
    for dataset in args.datasets:
        data = load_ts_dataset(dataset)
        for arm, family, deg2 in arms:
            for lr in args.lrs:
                for seed in args.seeds:
                    if (arm, seed, lr, dataset) in done:
                        print(f"skip: {arm} s{seed} lr{lr:g} {dataset}")
                        continue
                    run_ts_cell(arm, family, deg2, seed, lr, dataset,
                                args.out, device, data=data)


if __name__ == "__main__":
    main()
