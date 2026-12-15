"""Train time-series classifiers and record final and best-epoch test accuracy."""

import json
import math
import time
from pathlib import Path

import torch

from .block import param_groups
from .config import Step2Config
from .train import append_row
from .ts_model import TSClassifier
from .ts_tasks import load_ts_dataset

TS_CSV_HEADER = ("arm,family,use_degree2,seed,lr,dataset,epochs,params,"
                 "final_acc,best_acc,best_epoch,wall_s\n")

TS_DIMS = {
    "character_trajectories": dict(d_model=32, n_blocks=2, n_heads=2,
                                   head_dim=16, key_dim=16, gen_width=16),
    "two_patterns": dict(d_model=320, n_blocks=3, n_heads=10, head_dim=32,
                         key_dim=16, gen_width=160),
}
TS_EPOCHS = {"character_trajectories": 30, "two_patterns": 25}


def ts_append_row(csv_path, line):
    append_row(csv_path, line, TS_CSV_HEADER)


def ts_completed(csv_path):
    import csv as csvmod
    path = Path(csv_path)
    if not path.exists():
        return set()
    with open(path) as f:
        return {(r["arm"], int(r["seed"]), float(r["lr"]), r["dataset"])
                for r in csvmod.DictReader(f)}


@torch.no_grad()
def test_accuracy(model, data, device, batch=128):
    model.eval()
    correct = 0
    x, ln, y = data["x_test"], data["len_test"], data["y_test"]
    for i in range(0, len(x), batch):
        logits = model(x[i:i + batch].to(device), ln[i:i + batch])
        correct += (logits.argmax(-1).cpu() == y[i:i + batch]).sum().item()
    model.train()
    return correct / len(x)


def run_ts_cell(arm, family, use_degree2, seed, lr, dataset, out_dir, device,
                batch=32, data=None):
    out_dir = Path(out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    run_name = f"{arm}_s{seed}_lr{lr:g}_{dataset}"
    if data is None:
        data = load_ts_dataset(dataset)
    epochs = TS_EPOCHS[dataset]

    torch.manual_seed(seed)
    cfg_kw = dict(TS_DIMS[dataset], family=family, use_degree2=use_degree2,
                  input_dim=data["channels"], out_dim=data["classes"],
                  scan_fallback="fused", gate2_init=0.02 if use_degree2 else 0.0,
                  split_norms=use_degree2)
    if family == "attention":
        cfg_kw.update(use_degree2=False, split_norms=False, gate2_init=0.0)
    cfg = Step2Config(**cfg_kw)
    model = TSClassifier(cfg, data["channels"], data["classes"]).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=lr, betas=(0.9, 0.95))
    n = len(data["x_train"])
    steps_total = epochs * math.ceil(n / batch)
    warmup = max(20, steps_total // 10)

    def lr_mult(s):
        if s < warmup:
            return (s + 1) / warmup
        frac = (s - warmup) / max(1, steps_total - warmup)
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * frac))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    gen = torch.Generator().manual_seed(1234 + seed)
    ce = torch.nn.CrossEntropyLoss()

    model.train()
    t0 = time.perf_counter()
    best_acc, best_epoch = 0.0, -1
    with open(out_dir / "logs" / f"{run_name}.jsonl", "w") as log:
        for epoch in range(1, epochs + 1):
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                logits = model(data["x_train"][idx].to(device),
                               data["len_train"][idx])
                loss = ce(logits, data["y_train"][idx].to(device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            acc = test_accuracy(model, data, device)
            if acc > best_acc:
                best_acc, best_epoch = acc, epoch
            log.write(json.dumps({"epoch": epoch, "loss": loss.item(),
                                  "test_acc": acc}) + "\n")
            log.flush()
    wall = time.perf_counter() - t0
    final_acc = test_accuracy(model, data, device)
    print(f"  {run_name}: final {final_acc:.4f} best {best_acc:.4f} "
          f"(ep {best_epoch}) [{wall:.0f}s, {params:,} params]", flush=True)
    ts_append_row(out_dir / "results.csv",
                  f"{arm},{family},{use_degree2},{seed},{lr:g},{dataset},"
                  f"{epochs},{params},{final_acc:.4f},{best_acc:.4f},"
                  f"{best_epoch},{wall:.1f}\n")
    return final_acc
