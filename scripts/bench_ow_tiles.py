"""Tile/warp sweep for overwrite-frame Phase A at LM dims.

Run on a free GPU only:
  CUDA_VISIBLE_DEVICES=0 python3 scripts/bench_ow_tiles.py

Prints ms/step for pb in {2,4} and pair warps in {4,8} at the
overwrite-frame-gdn2-mq shape (B*H=512, L=512, C=128, P=8, N=16).
"""
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scan_ow_frame import scan_ow_frame


def _rand(B, L, n, P, device):
    g = torch.Generator(device="cpu").manual_seed(0)

    def t(*s):
        return torch.randn(*s, generator=g).to(device)

    log_alpha = -0.1 * torch.rand(B, L, n, generator=g).to(device)
    k = t(B, L, n)
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    w, r = -k, torch.sigmoid(t(B, L, n)) * k
    v, q, rq = t(B, L, P), t(B, L, n), t(B, L, n)
    return log_alpha, w, r, k, v, q, rq


def bench(pb, warps, iters=5):
    B, L, n, P, C = 512, 512, 16, 8, 128
    os.environ["STEP2_OW_PB"] = str(pb)
    os.environ["STEP2_OW_WARPS"] = str(warps)
    leaves = [x.clone().detach().requires_grad_(True)
              for x in _rand(B, L, n, P, "cuda")]

    def step():
        y1, y2, _ = scan_ow_frame(*leaves, impl="fused", chunk=C,
                                  weight="beta_r")
        (y1.pow(2).sum() + y2.pow(2).sum()).backward()
        for x in leaves:
            x.grad = None

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"pb={pb} warps={warps}  {ms:7.1f} ms/step  peak {peak:.2f} GB",
          flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return ms


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    best = None
    for pb in (2, 4):
        for warps in (4, 8):
            ms = bench(pb, warps)
            if best is None or ms < best[0]:
                best = (ms, pb, warps)
    print(f"winner: pb={best[1]} warps={best[2]} ({best[0]:.1f} ms)",
          flush=True)
