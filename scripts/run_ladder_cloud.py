"""Schedule recall experiments across GPUs, with one subprocess per run.

    python scripts/run_ladder_cloud.py --tasks mqar64v2 mqar96v2 \
        --arms d1-gdn2-cloud d1-gdn2-alloc-cloud d1-gdn2-ortho-cloud \
        --seeds 0 1 2 --out results_cloud

Use --tf32 0 --compile 0 for eager FP32. Check peak allocation before
increasing --workers-per-gpu, especially for the overwrite variants.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                             text=True, check=True).stdout
        return len([ln for ln in out.splitlines() if ln.startswith("GPU ")])
    except Exception:
        return 0


def make_slots(n_gpu, workers_per_gpu):
    """Scheduling slots as (gpu, worker) pairs, GPU-major so a partially
    filled queue spreads across cards before doubling up on one."""
    if n_gpu < 1 or workers_per_gpu < 1:
        raise ValueError("need >= 1 GPU and >= 1 worker per GPU")
    return [(gpu, w) for w in range(workers_per_gpu) for gpu in range(n_gpu)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--lrs", nargs="+", default=["1e-3"])
    ap.add_argument("--seeds", nargs="+", default=["0"])
    ap.add_argument("--steps", default="20000")
    ap.add_argument("--batch", default="32")
    ap.add_argument("--out", default="results_cloud")
    ap.add_argument("--gpus", type=int, default=None,
                    help="number of GPUs to use (default: all)")
    ap.add_argument("--workers-per-gpu", type=int, default=1,
                    help="cells to co-locate on each GPU (see docstring)")
    ap.add_argument("--tf32", default="1", choices=["0", "1"])
    ap.add_argument("--compile", default="1", choices=["0", "1"])
    ap.add_argument("--eval-batch", default="64",
                    help="STEP2_LM_EVAL_BATCH for the children (local default 16)")
    ap.add_argument("--compile-mode", default="default",
                    help="STEP2_CLOUD_COMPILE_MODE (see src/cloud.py)")
    ap.add_argument("--mps", action="store_true",
                    help="start the CUDA MPS daemon if it is not running "
                         "(recommended with --workers-per-gpu > 1)")
    args = ap.parse_args()

    args.out = str(Path(args.out).resolve())
    n_gpu = args.gpus or gpu_count()
    if n_gpu < 1:
        raise SystemExit("no GPUs visible")
    cells = [(t, a, lr, s) for t in args.tasks for a in args.arms
             for lr in args.lrs for s in args.seeds]
    log_dir = Path(args.out) / "launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    env_base = dict(os.environ)
    env_base.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # SNAP/PB/WARPS are left to cloud_env() in each child, which adapts
    # SNAP to the card's memory; explicit env here would override it.
    for key, val in (("STEP2_CLOUD_TF32", args.tf32),
                     ("STEP2_CLOUD_COMPILE", args.compile),
                     ("STEP2_CLOUD_COMPILE_MODE", args.compile_mode),
                     ("STEP2_LM_EVAL_BATCH", args.eval_batch)):
        env_base.setdefault(key, val)
    # compile / autotune artifacts shared across cells (same shape family)
    env_base.setdefault("TORCHINDUCTOR_CACHE_DIR",
                        str(Path(args.out).resolve() / ".inductor"))

    slots = make_slots(n_gpu, args.workers_per_gpu)
    # Co-located cells are launch-bound on the CPU side: give each child a
    # fixed intra-op thread budget instead of letting every process claim
    # all cores (oversubscription stalls the Python launch loops).
    threads = str(max(2, (os.cpu_count() or 2) // len(slots)))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env_base.setdefault(key, threads)
    if args.workers_per_gpu > 1:
        mps_up = subprocess.run(["pgrep", "-f", "nvidia-cuda-mps-control"],
                                capture_output=True).returncode == 0
        if not mps_up and args.mps:
            subprocess.run(["nvidia-cuda-mps-control", "-d"], check=False)
            mps_up = subprocess.run(
                ["pgrep", "-f", "nvidia-cuda-mps-control"],
                capture_output=True).returncode == 0
        print(f"co-locating {args.workers_per_gpu}/GPU, {threads} CPU threads "
              f"each, MPS daemon: {'yes' if mps_up else 'NO (pass --mps)'}",
              flush=True)
    print(f"{len(cells)} cells on {n_gpu} GPUs x {args.workers_per_gpu} "
          f"workers -> {args.out}", flush=True)
    running = {}          # (gpu, worker) -> (Popen, cell, logfile)
    queue = list(cells)
    failed = []
    while queue or running:
        for slot in list(running):
            proc, cell, logf = running[slot]
            if proc.poll() is not None:
                tag = "done" if proc.returncode == 0 else \
                      f"FAILED rc={proc.returncode} (log: {logf})"
                print(f"[gpu{slot[0]}.{slot[1]}] {':'.join(cell)} {tag}",
                      flush=True)
                if proc.returncode != 0:
                    failed.append(cell)
                del running[slot]
        for slot in slots:
            if slot in running or not queue:
                continue
            gpu, worker = slot
            task, arm, lr, seed = cell = queue.pop(0)
            logf = log_dir / f"{task}_{arm}_lr{lr}_s{seed}.log"
            env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu))
            cmd = [sys.executable, "scripts/run_lm.py", "--task", task,
                   "--arms", arm, "--lrs", lr, "--seeds", seed,
                   "--steps", args.steps, "--batch", args.batch,
                   "--out", args.out]
            with open(logf, "ab") as fh:
                proc = subprocess.Popen(cmd, cwd=REPO, env=env,
                                        stdout=fh, stderr=subprocess.STDOUT)
            running[slot] = (proc, cell, logf)
            print(f"[gpu{gpu}.{worker}] start {':'.join(cell)}", flush=True)
        time.sleep(10)
    print(f"all cells finished; {len(failed)} failed", flush=True)
    for cell in failed:
        print(f"  FAILED {':'.join(cell)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
