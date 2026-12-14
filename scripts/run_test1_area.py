"""Test 1 (c): the signed-area task as a positive control for A0-A3.

Reported separately; it plays no part in the Test 1 verdict
(DECISION_RULES.md 4.6). Per-position running-area supervision, trained at
L=128, scored at 128/256/512/1024 under both increment laws (the JSONL
carries r2_* Brownian and r2ss_* same-sigma). Same four arms as the enwik8
runs at the signed-area model size; A1-A3 return the new projection's
parameters from the FFN exactly as there.

    python scripts/run_test1_area.py --lrs 3e-4 1e-3 3e-3 --seeds 0 1 2
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Step2Config
from src.train import completed_runs, make_eval_sets, run_cell, set_protocol

D_MODEL = Step2Config().d_model
MATCH = {"ffn_hidden": 3 * D_MODEL // 2}
ARMS = {
    "t1-a0": {},
    "t1-a1": {"centred_write": True, **MATCH},
    "t1-a2": {"value_decay": True, **MATCH},
    "t1-a3": {"centred_write": True, "value_decay": True, **MATCH},
}
TRAIN_L, EVAL_LS = 128, (256, 512, 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lrs", type=float, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--out", default="results_t1_area")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    set_protocol(device.type)
    eval_sets = make_eval_sets(EVAL_LS)
    done = completed_runs(Path(args.out) / "results.csv")
    for arm in args.arms:
        for lr in args.lrs:
            for seed in args.seeds:
                key = (arm, seed, lr, args.steps, TRAIN_L, "per_position")
                if key in done:
                    print(f"skip (done): {key}")
                    continue
                print(f"== {arm} lr={lr:g} seed={seed}", flush=True)
                try:
                    run_cell(arm, "gdn2", False, seed, lr, args.steps,
                             args.out, device, train_L=TRAIN_L,
                             eval_Ls=EVAL_LS, eval_sets=eval_sets,
                             log_every=500, supervision="per_position",
                             cfg_overrides={"scan_impl": "fused", **ARMS[arm]})
                except FloatingPointError as e:
                    print(f"DIVERGED: {e}", flush=True)


if __name__ == "__main__":
    main()
