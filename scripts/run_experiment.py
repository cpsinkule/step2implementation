"""Run a single-device signed-area experiment with recurrent and attention models."""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import write_report
from src.train import make_eval_sets, run_cell, set_protocol

ARMS = [
    ("step2-gdn2", "gdn2", True),
    ("d1-gdn2", "gdn2", False),
    ("d1-mamba2", "mamba2", False),
    ("attn", "attention", False),      # transformer control (O(L) cache, RoPE)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--supervision", default="per_position",
                    choices=["final", "per_position"],
                    help="score the last position or every prefix")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-4])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if os.environ.get("STEP2_REQUIRE_CUDA") == "1" and args.device != "cuda":
        raise SystemExit("STEP2_REQUIRE_CUDA=1 but CUDA is not available")
    device = torch.device(args.device)
    set_protocol(device.type)
    print(f"device: {device}, steps/cell: {args.steps}, "
          f"cells: {len(ARMS) * len(args.seeds) * len(args.lrs)}")

    eval_sets = make_eval_sets((256, 512, 1024))
    for arm, family, use_degree2 in ARMS:
        for lr in args.lrs:
            for seed in args.seeds:
                print(f"== {arm} lr={lr:g} seed={seed}")
                run_cell(arm, family, use_degree2, seed, lr, args.steps,
                         args.out, device, eval_sets=eval_sets,
                         train_L=256, eval_Ls=(256, 512, 1024),
                         supervision=args.supervision)
    write_report(Path(args.out))


if __name__ == "__main__":
    main()
