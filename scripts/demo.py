"""Check signed-area reconstruction or benchmark the GDN2 backbone."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block import Backbone, param_groups
from src.config import Step2Config
from src.scan import scan
from src.tasks import final_mse, make_signed_area_batch
from src.train import set_protocol


def check_area(device):
    """Identity transitions and unit writes turn the scan into a signed-area calculator."""
    gen = torch.Generator().manual_seed(0)
    x, target = make_signed_area_batch(gen, 4, 128, device=device, per_position=True)
    # The (0, 1) entry of Ω is the signed area. The ordinary readout is unused.
    qa, qb = torch.eye(2, device=device)
    args = (torch.zeros_like(x), None, None, x, torch.ones_like(x[..., :1]),
            torch.zeros_like(x), qa.expand_as(x), qb.expand_as(x))
    for impl in ("reference", "chunked", "matmul"):
        _, y2, _ = scan(*args, impl=impl, chunk=32)
        area = y2.squeeze(-1)
        torch.testing.assert_close(area, target, rtol=1e-5, atol=1e-6)
        error = (area - target).abs().max().item()
        print(f"{impl:10s}  max absolute error in running area  {error:.2e}")


def bench(device, batch, length, iters):
    """Wall time for forward, scalar loss, backward, and clearing gradients."""
    from src.fused import HAS_TRITON

    torch.manual_seed(0)
    cfg = Step2Config(gate2_init=0.02, split_norms=True)
    model = Backbone(cfg).to(device).train()
    x = torch.randn(batch, length, 2, device=device)
    cuda = device.type == "cuda"
    implementations = ["chunked", "matmul"]
    if cuda and HAS_TRITON:
        implementations.extend(["fused", "no_replay"])

    def step():
        y = model(x)
        y.square().mean().backward()
        model.zero_grad(set_to_none=True)
        return y.detach()

    print(json.dumps(dict(device=torch.cuda.get_device_name(device) if cuda else "cpu",
                          torch=torch.__version__, cuda=torch.version.cuda,
                          batch=batch, length=length, chunk=cfg.chunk, warmup=3,
                          iterations=iters, params=sum(p.numel() for p in model.parameters()))))
    baseline = None
    for impl in implementations:
        cfg.scan_impl = impl
        for _ in range(3):
            y = step()
        if baseline is None:
            baseline = y
        torch.testing.assert_close(y, baseline, atol=1e-4, rtol=1e-4)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(iters):
            start = time.perf_counter()
            step()
            if cuda:
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - start) * 1000)
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
        print(json.dumps(dict(impl=impl, median_ms=round(statistics.median(times), 3),
                              peak_mib=round(peak, 1) if cuda else None,
                              max_output_error=(y - baseline).abs().max().item(),
                              samples_ms=[round(t, 3) for t in times])), flush=True)


def overfit(device):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    B, L, steps = 32, 256, 300
    x, target = make_signed_area_batch(gen, B, L, device=device)
    print(f"signed-area overfit: one fixed batch B={B} L={L}, {steps} steps")
    print(f"target variance: {(target - target.mean()).square().mean().item():.4f}\n")
    for name, use_degree2 in [("step-2 (gdn2 + Λ²)", True), ("degree-1 (gdn2)", False)]:
        torch.manual_seed(0)
        cfg = Step2Config(family="gdn2", use_degree2=use_degree2,
                          input_dim=2, out_dim=1)
        model = Backbone(cfg).to(device)
        opt = torch.optim.AdamW(param_groups(model, 0.01), lr=1e-3, betas=(0.9, 0.95))
        print(f"--- {name} ({sum(p.numel() for p in model.parameters()):,} params)")
        for step in range(1, steps + 1):
            loss = final_mse(model(x), target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 25 == 0:
                print(f"  step {step:4d}  loss {loss.item():.6f}")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="time forward and backward")
    parser.add_argument("--overfit", action="store_true", help="fit one fixed batch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    device = torch.device(args.device)
    set_protocol(device.type)
    if args.bench:
        if min(args.batch, args.length, args.iters) < 1 or args.length % 64:
            parser.error("batch and iters must be positive, length must be a positive multiple of 64")
        bench(device, args.batch, args.length, args.iters)
    if args.overfit:
        overfit(device)
    if not (args.bench or args.overfit):
        check_area(device)


if __name__ == "__main__":
    main()
