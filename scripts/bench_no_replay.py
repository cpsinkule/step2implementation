"""Time full Step2 scans on a fixed synthetic batch with CUDA graphs."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fused import fused_tiles
from src.scan import scan, scan_no_replay
from src.train import set_protocol


def inputs(batch_heads, length):
    def rand(d=16):
        return torch.randn(batch_heads, length, d, device="cuda")

    def unit():
        return torch.nn.functional.normalize(rand(), dim=-1)

    k = unit()
    xs = (-torch.rand_like(k) * .3, -k, rand().sigmoid() * k, k, rand(32), unit(), unit(), unit())
    return [x.requires_grad_() for x in xs], (rand(32), rand(32))


def measure(impl, xs, weights, chunk, iters):
    def forward():
        if impl == "no_replay":
            return scan_no_replay(*xs, chunk=chunk, return_state=False)[:2]
        return scan(*xs, impl=impl, chunk=chunk)[:2]

    def step():
        return torch.autograd.grad(forward(), xs, weights)

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    # Eager peak above inputs. Separate graphs keep saved tensors live longer.
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    step()
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(fwd):
        ys = forward()
    fwd.replay()
    with torch.cuda.graph(bwd):
        grads = torch.autograd.grad(ys, xs, weights)
    bwd.replay()
    events = []
    for _ in range(iters):
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        fwd.replay()
        b.record()
        bwd.replay()
        c.record()
        events.append((a, b, c))
    torch.cuda.synchronize()

    def median(i, j):
        return round(statistics.median(row[i].elapsed_time(row[j]) for row in events), 4)

    stats = dict(impl=impl, forward_ms=median(0, 1), backward_ms=median(1, 2),
                 combined_ms=median(0, 2), peak_mib=round(peak, 1))
    return stats, [t.detach().cpu() for t in (*ys, *grads)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--batch-heads", type=int, default=32)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    if min(*args.lengths, args.batch_heads, args.iters) < 1 or any(
            n > 38 and n % 32 for n in args.lengths):
        parser.error("use positive sizes and multiples of 32 above 38 for the fused baseline")
    set_protocol("cuda")
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          batch_heads=args.batch_heads, iters=args.iters,
                          fused_tiles=fused_tiles(True))))
    with torch.cuda.stream(torch.cuda.Stream()):
        for length in args.lengths:
            torch.manual_seed(length)
            chunk = length if length <= 38 else 32
            xs, weights = inputs(args.batch_heads, length)
            baseline, ref = measure("fused", xs, weights, chunk, args.iters)
            current, actual = measure("no_replay", xs, weights, chunk, args.iters)
            torch.testing.assert_close(actual, ref, atol=1e-4, rtol=1e-4)
            print(json.dumps(dict(length=length, chunk=chunk, baseline=baseline, current=current,
                                  max_difference=max((x - y).abs().max().item()
                                                     for x, y in zip(actual, ref)))), flush=True)


if __name__ == "__main__":
    main()
