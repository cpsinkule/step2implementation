"""Profile forward, backward and AdamW on a fixed synthetic MQAR batch.

Compare eager execution, torch.compile and TF32 for degree-one GDN2.
Use --sweep-fused to vary the tile size and warp count. Each configuration
appends one JSON record with elapsed time, memory and kernel statistics.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block import Backbone, param_groups
from src.config import Step2Config
from src.lm_tasks import LM_TASKS
from src.train_lm import LM_DIMS

ARM_CFG = {
    "d1-gdn2": {},
    "d1-gdn2-alloc": {"alloc_mode": "pairwise", "alloc_weight": 1e-2,
                      "alloc_chunk": 64},
}
CONFIGS = [
    # tag, scan_impl, compile, tf32
    ("local", "fused", "0", "0"),
    ("cloud-eager", "cloud", "0", "0"),
    ("cloud-compile", "cloud", "1", "0"),
    ("cloud-full", "cloud", "1", "1"),
]


def build(arm, scan_impl, task, device):
    torch.manual_seed(0)
    kw = dict(LM_DIMS, family="gdn2", use_degree2=False, vocab=task.vocab,
              input_dim=None, out_dim=task.vocab, scan_impl=scan_impl,
              gate2_init=0.02, split_norms=False, **ARM_CFG[arm])
    model = Backbone(Step2Config(**kw)).to(device)
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=1e-3,
                            betas=(0.9, 0.95))
    return model, opt


def make_step(arm, scan_impl, task, x, t):
    model, opt = build(arm, scan_impl, task, x.device)
    from src.cloud import compile_model
    fwd = compile_model(model) if scan_impl == "cloud" else model
    alloc = model.cfg.alloc_mode != "none"

    def step():
        pred = fwd(x)
        loss = task.loss(pred, t)
        if alloc:
            loss = loss + model.cfg.alloc_weight * model.auxiliary_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss

    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=list(ARM_CFG))
    ap.add_argument("--configs", nargs="+", default=[c[0] for c in CONFIGS])
    ap.add_argument("--out", default="results_d1_cloud_bench.jsonl")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-l", type=int, default=512)
    ap.add_argument("--sweep-fused", action="store_true")
    ap.add_argument("--pb", nargs="+", type=int, default=[4, 8, 16, 32])
    ap.add_argument("--warps", nargs="+", type=int, default=[2, 4, 8])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    device = torch.device("cuda")
    task = LM_TASKS["mqar64v2"]
    gen = torch.Generator().manual_seed(0)
    x, t = task.make_batch(gen, args.batch, args.train_l, device)
    card = torch.cuda.get_device_name(0)
    print(f"{card}  torch {torch.__version__}  B={args.batch} L={args.train_l}")

    from torch.profiler import ProfilerActivity, profile
    configs = [c for c in CONFIGS if c[0] in args.configs]
    if args.sweep_fused:
        configs += [(f"cloud-compile-pb{pb}-w{w}", "cloud", "1", "0", pb, w)
                    for pb in args.pb for w in args.warps]
    for arm in args.arms:
        for cfg in configs:
            tag, scan_impl, comp, tf32 = cfg[:4]
            pb, warps = (cfg[4], cfg[5]) if len(cfg) > 4 else (None, None)
            for key, val in (("STEP2_FUSED_PB", pb), ("STEP2_FUSED_WARPS", warps)):
                if val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = str(val)
            os.environ["STEP2_CLOUD_COMPILE"] = comp
            os.environ["STEP2_CLOUD_TF32"] = tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch._dynamo.reset()
            step = make_step(arm, scan_impl, task, x, t)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                for _ in range(args.warmup):
                    step()
            except Exception as e:      # a tile config the card can't run
                print(f"{arm:14s} {tag:24s} FAILED {type(e).__name__}: "
                      f"{str(e)[:120]}", flush=True)
                del step
                torch._dynamo.reset()
                torch.cuda.empty_cache()
                continue
            torch.cuda.synchronize()
            warm_s = time.perf_counter() - t0
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(args.steps):
                loss = step()
            torch.cuda.synchronize()
            s_per_step = (time.perf_counter() - t0) / args.steps
            peak = torch.cuda.max_memory_allocated() / 2**30
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                step()
                torch.cuda.synchronize()
            ka = prof.key_averages()
            launches = sum(e.count for e in ka)
            cuda_ms = sum(e.device_time_total for e in ka) / 1e3
            phase_a_ms = sum(e.device_time_total for e in ka
                             if "_phase_a" in e.key) / 1e3
            row = {"card": card, "arm": arm, "tag": tag, "scan_impl": scan_impl,
                   "compile": comp == "1", "tf32": tf32 == "1",
                   "fused_pb": pb, "fused_warps": warps,
                   "compile_mode": os.environ.get("STEP2_CLOUD_COMPILE_MODE",
                                                  "default"),
                   "s_per_step": round(s_per_step, 4),
                   "warmup_s": round(warm_s, 1), "peak_gb": round(peak, 2),
                   "launches_per_step": launches,
                   "cuda_ms_per_step": round(cuda_ms, 1),
                   "phase_a_ms": round(phase_a_ms, 1),
                   "loss": round(loss.item(), 4)}
            print(f"{arm:14s} {tag:24s} {s_per_step*1e3:7.1f} ms/step  "
                  f"launches {launches:5d}  cuda {cuda_ms:6.1f} ms "
                  f"(phaseA {phase_a_ms:5.1f})  peak {peak:.2f} GB  "
                  f"warmup {warm_s:5.1f}s  loss {loss.item():.4f}", flush=True)
            with open(args.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            del step, loss
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
