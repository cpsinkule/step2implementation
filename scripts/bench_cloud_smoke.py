"""Cloud smoke benchmark: full-model train-step timing for the cloud arms.

Times fwd+bwd+optimizer on synthetic mqar32 batches at LM dims (d256,
4 blocks, B=32, L=512) across the profile matrix:

  local-mq       H16xP8  fused, SNAP=8 PB=2 (the 2080 Ti reference config)
  cloud-base     H16xP16 cloud scan, SNAP=1 PB=4, fp32
  cloud-tf32     H16xP16 + TF32 matmuls
  cloud-full     H16xP16 + TF32 + compiled Phase B/C
  cloud-p32      H8xP32  full cloud profile (baseline geometry)
  cloud-ow       H16xP16 overwrite (non-frame), full cloud profile

Run: python scripts/bench_cloud_smoke.py [--steps 30] [--warmup 10]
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
    "overwrite-frame-gdn2-mq": {
        "deg2_mode": "overwrite_frame", "frame_r": "learned",
        "frame_b": "y1", "overwrite_weight": "beta_r",
        "scan_impl": "fused", "n_heads": 16, "head_dim": 8, "chunk": 128},
    "overwrite-frame-gdn2-cloud": {
        "deg2_mode": "overwrite_frame", "frame_r": "learned",
        "frame_b": "y1", "overwrite_weight": "beta_r",
        "scan_impl": "cloud", "n_heads": 16, "head_dim": 16, "chunk": 128},
    "overwrite-frame-gdn2-cloud-p32": {
        "deg2_mode": "overwrite_frame", "frame_r": "learned",
        "frame_b": "y1", "overwrite_weight": "beta_r",
        "scan_impl": "cloud", "n_heads": 8, "head_dim": 32, "chunk": 128},
    "overwrite-v2-gdn2-cloud": {
        "deg2_mode": "overwrite", "overwrite_q": "tied",
        "overwrite_b": "y1", "overwrite_weight": "beta_r",
        "scan_impl": "cloud", "n_heads": 16, "head_dim": 16, "chunk": 128},
}

LOCAL_ENV = {"STEP2_OW_SNAP": "8", "STEP2_OW_PB": "2", "STEP2_OW_WARPS": "8",
             "STEP2_CLOUD_COMPILE": "0"}
# SNAP adapts to the card (40 GB OOMs at P=16 x SNAP=1) via _default_snap
CLOUD_ENV = {"STEP2_OW_PB": "4", "STEP2_OW_WARPS": "4",
             "STEP2_CLOUD_COMPILE": "0"}

CONFIGS = [
    ("local-mq", "overwrite-frame-gdn2-mq", LOCAL_ENV, False, False),
    ("cloud-base", "overwrite-frame-gdn2-cloud", CLOUD_ENV, False, False),
    ("cloud-tf32", "overwrite-frame-gdn2-cloud", CLOUD_ENV, True, False),
    ("cloud-full", "overwrite-frame-gdn2-cloud", CLOUD_ENV, True, True),
    ("cloud-p32", "overwrite-frame-gdn2-cloud-p32", CLOUD_ENV, True, True),
    ("cloud-ow", "overwrite-v2-gdn2-cloud", CLOUD_ENV, True, True),
]


def bench_one(tag, arm, env, tf32, compile_, steps, warmup, batch=32):
    task = LM_TASKS["mqar32"]
    for key in ("STEP2_OW_SNAP", "STEP2_OW_PB", "STEP2_OW_WARPS"):
        os.environ.pop(key, None)   # unset keys fall to cloud_env defaults
    for key, val in env.items():
        os.environ[key] = val
    os.environ["STEP2_CLOUD_COMPILE"] = "1" if compile_ else "0"
    os.environ["STEP2_CLOUD_TF32"] = "1" if tf32 else "0"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.manual_seed(0)
    cfg_kw = dict(LM_DIMS, family="gdn2", use_degree2=True,
                  vocab=task.vocab, input_dim=None, out_dim=task.vocab,
                  gate2_init=0.02, split_norms=True, scan_impl="fused")
    cfg_kw.update(ARM_CFG[arm])
    model = Backbone(Step2Config(**cfg_kw)).cuda()
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=1e-3,
                            betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(0)
    train_L = 512

    def step():
        x, target = task.make_batch(gen, batch, train_L)
        loss = task.loss(model(x.cuda()), target.cuda())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss

    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        loss = step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / steps
    peak = torch.cuda.max_memory_allocated() / 2**30
    row = dict(tag=tag, arm=arm, tf32=tf32, compiled=compile_,
               s_per_step=round(dt, 3), peak_gb=round(peak, 2),
               loss=round(loss.item(), 4))
    print(json.dumps(row), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--only", nargs="+", default=None)
    args = ap.parse_args()
    assert torch.cuda.is_available()
    print(f"# {torch.cuda.get_device_name(0)}", flush=True)
    rows = []
    for tag, arm, env, tf32, compile_ in CONFIGS:
        torch.cuda.empty_cache()
        if args.only and tag not in args.only:
            continue
        warm = args.warmup + (10 if compile_ else 0)
        try:
            rows.append(bench_one(tag, arm, env, tf32, compile_,
                                  args.steps, warm))
        except Exception as e:
            print(json.dumps(dict(tag=tag, arm=arm, error=repr(e)[:300])),
                  flush=True)
    out = Path("results_cloud_smoke.jsonl")
    with open(out, "a") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"# wrote {out}", flush=True)


if __name__ == "__main__":
    main()
