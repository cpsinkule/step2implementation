"""CLI wrapper around run_cell: one process = one (arm × seed × lr) cell.

Launched by scripts/launch_grid.py with CUDA_VISIBLE_DEVICES pinned to one GPU.
Pins the fp32 protocol (TF32 off) so A100/H100 results stay comparable with
the 2080 Ti baseline.
"""
import argparse
import os

import torch

from .train import run_cell, set_protocol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--family", required=True,
                    choices=["mamba2", "gdn", "gdn2", "attention"])
    ap.add_argument("--degree2", type=int, required=True, choices=[0, 1])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--train-l", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--supervision", default="final",
                    choices=["final", "per_position"])
    ap.add_argument("--gate2-init", type=float, default=0.0)
    ap.add_argument("--split-norms", action="store_true")
    ap.add_argument("--scan-impl", choices=["auto", "chunked", "fused", "no_replay"],
                    help="auto uses no_replay for supported Step2 scans (default)")
    ap.add_argument("--scan-fallback", choices=["chunked", "fused"],
                    help="backend for unsupported auto scans (default: chunked)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if os.environ.get("STEP2_REQUIRE_CUDA") == "1" and not torch.cuda.is_available():
        raise SystemExit("STEP2_REQUIRE_CUDA=1 but CUDA is not available")
    device = torch.device(args.device)
    set_protocol(device.type)
    overrides = {}
    if args.gate2_init:
        overrides["gate2_init"] = args.gate2_init
    if args.split_norms:
        overrides["split_norms"] = True
    if args.scan_fallback:
        overrides["scan_fallback"] = args.scan_fallback
    if args.scan_impl:
        impl = args.scan_impl
        if impl == "no_replay" and (not args.degree2 or args.family not in ("gdn", "gdn2")):
            impl = "fused"
        overrides["scan_impl"] = impl
    run_cell(args.arm, args.family, bool(args.degree2), args.seed, args.lr,
             args.steps, args.out, device, train_L=args.train_l,
             log_every=args.log_every, compile_scan=args.compile,
             ckpt_every=args.ckpt_every, supervision=args.supervision,
             cfg_overrides=overrides or None)


if __name__ == "__main__":
    main()
