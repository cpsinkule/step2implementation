"""Compare Triton and matrix scans on MQAR and enwik8 training shapes."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.block import Backbone
from src.config import Step2Config
from src.lm_tasks import LM_TASKS
from src.train import set_protocol
from src.train_lm import LM_DIMS


def bench(impl, task_name, L, tf32=False, iters=10):
    torch.manual_seed(0)
    set_protocol("cuda")
    if tf32:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    task = LM_TASKS[task_name]
    cfg = Step2Config(**LM_DIMS, family="gdn2", use_degree2=True,
                      vocab=task.vocab, input_dim=None, out_dim=task.vocab,
                      scan_impl=impl, gate2_init=0.02, split_norms=True)
    m = Backbone(cfg).cuda().train()
    gen = torch.Generator().manual_seed(0)
    x, t = task.make_batch(gen, 32, L)
    x, t = x.cuda(), t.cuda()

    def step():
        task.loss(m(x), t).backward()
        m.zero_grad(set_to_none=True)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{task_name:7s} L={L:4d} {impl:7s} tf32={int(tf32)} "
          f"{ms:7.1f} ms/step  peak {peak:.1f} GB", flush=True)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    for task, length in (("mqar", 256), ("enwik8", 512)):
        for impl, tf32 in (("fused", False), ("matmul", False), ("matmul", True)):
            try:
                bench(impl, task, length, tf32=tf32)
            except torch.OutOfMemoryError:
                print(f"{task} {impl} tf32={tf32}: out of memory", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
