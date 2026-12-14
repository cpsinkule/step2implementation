"""Measure aggregate training throughput with concurrent workers on one GPU."""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def worker_main(args):
    sys.path.insert(0, str(ROOT))
    import torch

    from src.block import Backbone, param_groups
    from src.config import Step2Config
    from src.tasks import make_signed_area_batch
    from src.train import set_protocol

    set_protocol("cuda")
    torch.manual_seed(0)
    cfg = Step2Config(family="gdn2", use_degree2=True, input_dim=2, out_dim=1,
                      compile_scan=args.compile)
    model = Backbone(cfg).to("cuda").train()
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=1e-3, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(1)
    x, target = make_signed_area_batch(gen, args.batch, args.train_l, device="cuda")

    def step():
        loss = (model(x)[:, -1] - target).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    rate = args.steps / (time.perf_counter() - t0)
    print(f"STEPS_PER_S {rate:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-l", type=int, default=256)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--compile", action="store_true",
                    help="match the grid's setting for the final sizing check "
                         "(first run pays compile time once via the shared cache)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        worker_main(args)
        return

    mps = subprocess.run(["pgrep", "-f", "nvidia-cuda-mps-control"],
                         capture_output=True).returncode == 0
    print(f"gpu {args.gpu}  B={args.batch} L={args.train_l}  "
          f"compile={args.compile}  MPS daemon: {'yes' if mps else 'NO'}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu,
               TORCHINDUCTOR_CACHE_DIR=str(ROOT / "results" / ".inductor"))
    child = [sys.executable, __file__, "--worker",
             "--batch", str(args.batch), "--train-l", str(args.train_l),
             "--steps", str(args.steps), "--warmup", str(args.warmup)]
    if args.compile:
        child.append("--compile")

    base = None
    print(f"{'workers':>8} {'per-worker':>12} {'aggregate':>11} {'scaling':>9} "
          f"{'per-worker slowdown':>20}")
    for n in args.workers:
        procs = [subprocess.Popen(child, env=env, cwd=ROOT,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True) for _ in range(n)]
        rates = []
        for p in procs:
            out, err = p.communicate()
            m = re.search(r"STEPS_PER_S ([\d.]+)", out)
            if p.returncode != 0 or not m:
                print(f"worker failed (rc={p.returncode}):\n{err[-2000:]}")
                sys.exit(1)
            rates.append(float(m.group(1)))
        agg = sum(rates)
        if base is None:
            base = agg
        print(f"{n:>8} {sum(rates)/n:>10.2f}/s {agg:>9.2f}/s "
              f"{agg/base:>8.2f}x {n/ (agg/base):>19.2f}x")
    print("\nscaling = aggregate throughput vs 1 worker (higher is better);\n"
          "per-worker slowdown multiplies the critical path (the longest cell).\n"
          "Pick workers-per-gpu where scaling still grows meaningfully.")


if __name__ == "__main__":
    main()
