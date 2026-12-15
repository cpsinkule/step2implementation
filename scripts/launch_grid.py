"""Schedule signed-area runs by estimated cost on one or more GPUs.

Completed runs are skipped and interrupted runs resume from checkpoints.
Use --dry-run to inspect the schedule without starting workers.
"""

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.report import write_report
from src.train import completed_runs

ROOT = Path(__file__).resolve().parents[1]

ARM_DEFS = {
    "step2-gdn2": ("gdn2", True),
    "step2-gdn": ("gdn", True),
    "step2-mamba2": ("mamba2", True),
    "d1-gdn2": ("gdn2", False),
    "d1-gdn": ("gdn", False),
    "d1-mamba2": ("mamba2", False),
    "attn": ("attention", False),      # transformer control (O(L) cache, RoPE)
}
# Relative per-step cost (measured on the 2080 Ti at L=512, fwd+bwd):
# step-2 gdn2 ≈ 1.09 s vs d1-gdn2 99 ms vs d1-mamba2 49 ms per iter.
ARM_WEIGHT = {"step2-gdn2": 22, "step2-gdn": 22, "step2-mamba2": 13,
              "d1-gdn2": 2, "d1-gdn": 2, "d1-mamba2": 1, "attn": 1}

PRESETS = {
    "quick": dict(arms=["step2-gdn2", "d1-gdn2", "d1-mamba2", "attn"],
                  seeds=[0, 1], lrs=[1e-3, 3e-4], steps=4000, log_every=250,
                  supervision="final", train_l=256),
    "full": dict(arms=["step2-gdn2", "step2-mamba2", "d1-gdn2", "d1-mamba2",
                       "attn"],
                 seeds=[0, 1, 2], lrs=[1e-3, 3e-4], steps=20000, log_every=500,
                 supervision="final", train_l=256),
    "pp": dict(arms=["step2-gdn2", "step2-mamba2", "d1-gdn2", "d1-mamba2",
                     "attn"],
               seeds=[0, 1, 2], lrs=[1e-3, 3e-4], steps=20000, log_every=500,
               supervision="per_position", train_l=128),
    # Separate normalization and a nonzero initial area gate.
    "pp2": dict(arms=["step2-gdn2", "step2-mamba2", "d1-gdn2", "d1-mamba2",
                      "attn"],
                seeds=[0, 1, 2], lrs=[1e-3, 3e-4], steps=20000, log_every=500,
                supervision="per_position", train_l=128,
                cell_extra=["--gate2-init", "0.02", "--split-norms",
                            "--scan-impl", "fused"],
                # The two per-position grids share filenames.
                default_out="results_pp2"),
}


def gpu_indices():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def build_cells(arms, seeds, lrs, steps, train_L):
    cells = []
    for arm in arms:
        family, degree2 = ARM_DEFS[arm]
        for lr in lrs:
            for seed in seeds:
                cells.append(dict(arm=arm, family=family, degree2=degree2,
                                  seed=seed, lr=lr, steps=steps, train_L=train_L,
                                  cost=ARM_WEIGHT[arm] * steps))
    cells.sort(key=lambda c: -c["cost"])       # longest-processing-time first
    return cells


def cell_cmd(c, args):
    cmd = [sys.executable, "-m", "src.cell_runner",
           "--arm", c["arm"], "--family", c["family"],
           "--degree2", str(int(c["degree2"])),
           "--seed", str(c["seed"]), "--lr", str(c["lr"]),
           "--steps", str(c["steps"]), "--train-l", str(c["train_L"]),
           "--out", args.out, "--log-every", str(args.log_every),
           "--ckpt-every", str(args.ckpt_every),
           "--supervision", args.supervision]
    cmd += args.cell_extra
    if args.compile:
        cmd.append("--compile")
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="pp")
    ap.add_argument("--arms", nargs="+", choices=list(ARM_DEFS))
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--lrs", type=float, nargs="+")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--train-l", type=int, default=None,
                    help="training length (default: preset-specific)")
    ap.add_argument("--log-every", type=int)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--gpus", nargs="+", help="GPU indices (default: all via nvidia-smi)")
    ap.add_argument("--workers-per-gpu", type=int, default=1,
                    help="co-located cell processes per GPU (the scan is "
                         "launch-bound, so >1 fills the gaps; start the MPS "
                         "daemon for best overlap; watch GPU memory: a heavy "
                         "cell needs ~3.5 GB at train_L=256)")
    # Compiling the loop can increase activation memory per worker.
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--out", default=None,
                    help="results dir (default: preset-specific)")
    ap.add_argument("--scan-impl", choices=["chunked", "fused", "no_replay"], default=None,
                    help="no_replay selects the fast Step2 GDN/GDN2 scan and fused controls")
    ap.add_argument("--smoke", action="store_true",
                    help="30-step run of every arm on one GPU, then exit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    preset = PRESETS[args.preset]
    arms = args.arms or preset["arms"]
    seeds = args.seeds if args.seeds is not None else preset["seeds"]
    lrs = args.lrs if args.lrs is not None else preset["lrs"]
    steps = args.steps or preset["steps"]
    args.log_every = args.log_every or preset["log_every"]
    args.supervision = preset["supervision"]
    args.cell_extra = list(preset.get("cell_extra", []))
    if args.scan_impl:
        if "--scan-impl" in args.cell_extra:
            args.cell_extra[args.cell_extra.index("--scan-impl") + 1] = args.scan_impl
        else:
            args.cell_extra += ["--scan-impl", args.scan_impl]
    if args.train_l is None:
        args.train_l = preset.get("train_l", 256)
    args.out = str(Path(args.out or ROOT / preset.get("default_out", "results")).resolve())

    if args.smoke:
        arms, seeds, lrs, steps = list(ARM_DEFS), [0], [1e-3], 30
        args.log_every, args.ckpt_every = 30, 0
        args.out = str(Path(args.out) / "smoke")

    gpus = args.gpus or (["auto"] if args.dry_run else gpu_indices())
    if not args.dry_run and not gpus:
        ap.error("no GPUs detected")
    cells = build_cells(arms, seeds, lrs, steps, args.train_l)
    done = completed_runs(Path(args.out) / "results.csv")
    todo = [c for c in cells
            if (c["arm"], c["seed"], float(c["lr"]), c["steps"], c["train_L"],
                args.supervision)
            not in done]
    print(f"gpus: {gpus}  cells: {len(cells)} total, "
          f"{len(cells) - len(todo)} done, {len(todo)} to run  "
          f"compile: {args.compile}")
    if args.dry_run:
        for c in todo:
            print(f"  cost {c['cost']:>7d}  {c['arm']} seed={c['seed']} lr={c['lr']:g}")
        return

    wpg = max(1, args.workers_per_gpu)
    if wpg > 1 and subprocess.run(["pgrep", "-f", "nvidia-cuda-mps-control"],
                                  capture_output=True).returncode != 0:
        print("note: MPS daemon not detected — co-located workers will still "
              "overlap, but `nvidia-cuda-mps-control -d` improves it")
    omp = str(max(1, min(8, (os.cpu_count() or 8) // (len(gpus) * wpg))))

    launcher_dir = Path(args.out) / "launcher"
    launcher_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failures = []

    def worker(gpu, wid):
        env = dict(os.environ,
                   CUDA_VISIBLE_DEVICES=gpu,
                   TORCHINDUCTOR_CACHE_DIR=str(Path(args.out) / ".inductor"),
                   OMP_NUM_THREADS=omp)
        while True:
            with lock:
                if not todo:
                    return
                c = todo.pop(0)
            name = f"{c['arm']}_s{c['seed']}_lr{c['lr']:g}"
            tag = f"gpu {gpu}" if wpg == 1 else f"gpu {gpu}.w{wid}"
            print(f"[{tag}] start {name}", flush=True)
            t0 = time.perf_counter()
            with open(launcher_dir / f"{name}.log", "a") as logf:
                ret = subprocess.run(cell_cmd(c, args), cwd=ROOT, env=env,
                                     stdout=logf, stderr=subprocess.STDOUT).returncode
            mins = (time.perf_counter() - t0) / 60
            status = "done" if ret == 0 else f"FAILED rc={ret}"
            print(f"[{tag}] {status} {name} ({mins:.1f} min)", flush=True)
            if ret != 0:
                with lock:
                    failures.append(name)

    threads = [threading.Thread(target=worker, args=(g, w))
               for g in gpus for w in range(wpg)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if failures:
        print(f"\n{len(failures)} cell(s) FAILED: {failures}")
        print("re-run this script to resume them from their checkpoints")
        sys.exit(1)
    if not args.smoke:
        write_report(Path(args.out))
    print("all cells complete")


if __name__ == "__main__":
    main()
