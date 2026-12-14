"""Train one signed-area configuration with fixed held-out walks.

A separate CPU generator drives training so checkpoints can restore data
order independently of the device. Evaluation uses the same unit Gaussian
increments for both scaling laws at a given sequence length.
"""

import fcntl
import json
import math
import os
import time
from pathlib import Path

import torch

from .block import Backbone, param_groups
from .config import Step2Config
from .tasks import make_signed_area_batch, task_loss

EVAL_EXAMPLES = 512
# STEP2_EVAL_BATCH: smaller eval micro-batches for state-heavy
# variants (sym2k/overwrite at long L) — identical eval results,
# less resident memory per forward.
EVAL_BATCH = int(os.environ.get("STEP2_EVAL_BATCH", 64))
WARMUP = 250
EVAL_SEED_BASE = 987654

CSV_HEADER = ("arm,family,use_degree2,seed,lr,steps,params,train_L,supervision,"
              "r2_256,r2_512,r2_1024,final_train_loss,wall_s\n")


def cell_run_name(arm, seed, lr, train_L, supervision):
    """Stem shared by log files, checkpoints and the report loader."""
    return f"{arm}_s{seed}_lr{float(lr):g}_L{train_L}_{supervision}"


def cell_run_name_from_row(row):
    return cell_run_name(row["arm"], row["seed"], row["lr"], row["train_L"],
                         row.get("supervision", "final"))


def aux_loss_enabled(cfg):
    """True when the block computes an auxiliary loss the training loop must
    add: any alloc_mode other than "none" with a positive weight. (A
    "pairwise"-only check silently dropped the read-side loss.)"""
    return cfg.alloc_mode != "none" and cfg.alloc_weight > 0


def set_protocol(device_type="cuda"):
    torch.set_float32_matmul_precision("highest")
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def append_row(csv_path, line, header=CSV_HEADER):
    """Locked append; writes the header iff the file is empty (race-safe)."""
    with open(csv_path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if os.fstat(f.fileno()).st_size == 0:
                f.write(header)
            else:
                f.seek(0)
                first = f.readline()
                if first != header:
                    raise ValueError(
                        f"{csv_path} has a different schema than this code "
                        "writes — appending would silently misalign columns. "
                        "Point --out at a fresh directory.")
                f.seek(0, os.SEEK_END)
            f.write(line)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def completed_runs(csv_path):
    """Keys (arm, seed, lr, steps, train_L) already recorded in results.csv."""
    import csv as csvmod
    path = Path(csv_path)
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for row in csvmod.DictReader(f):
            done.add((row["arm"], int(row["seed"]), float(row["lr"]),
                      int(row["steps"]), int(row["train_L"]),
                      row.get("supervision", "final")))
    return done


def make_eval_sets(eval_Ls, step_std=None):
    """Fixed held-out sets. ``step_std is None`` → Brownian (L^-1/2).

    The per-L seed is ``EVAL_SEED_BASE + L`` regardless of ``step_std``, so
    Brownian and same-σ batches at a given L share unit Gaussians.
    """
    sets = {}
    for L in eval_Ls:
        gen = torch.Generator().manual_seed(EVAL_SEED_BASE + L)
        sets[int(L)] = make_signed_area_batch(
            gen, EVAL_EXAMPLES, int(L), step_std=step_std)
    return sets


def _union_train_L(eval_sets, train_L, eval_Ls):
    """Never drop in-distribution eval, even if the caller passed a truncated set."""
    if eval_sets is None:
        lengths = tuple(dict.fromkeys((int(train_L), *(int(L) for L in eval_Ls))))
        return make_eval_sets(lengths)
    out = {int(L): v for L, v in eval_sets.items()}
    train_L = int(train_L)
    if train_L not in out:
        out.update(make_eval_sets((train_L,)))
    return out


@torch.no_grad()
def eval_r2(model, eval_sets, device, batch=None):
    batch = EVAL_BATCH if batch is None else batch
    model.eval()
    out = {}
    for L, (x, target) in eval_sets.items():
        preds = []
        for i in range(0, x.shape[0], batch):
            xb = x[i:i + batch].to(device, non_blocking=True)
            preds.append(model(xb)[:, -1].cpu())
        pred = torch.cat(preds)
        err = (pred - target).square().mean()
        var = (target - target.mean()).square().mean()
        out[L] = (1.0 - err / var.clamp_min(1e-12)).item()
    model.train()
    return out


def lr_lambda(step, total):
    if step < WARMUP:
        return (step + 1) / WARMUP
    frac = (step - WARMUP) / max(1, total - WARMUP)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * frac))


def _save_ckpt(path, model, opt, train_gen, step, wall, extra=None):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    payload = {"model": model.state_dict(), "opt": opt.state_dict(),
               "train_gen": train_gen.get_state(), "step": step, "wall": wall}
    if extra:
        payload.update(extra)
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_cell(arm, family, use_degree2, seed, lr, steps, out_dir, device,
             train_L=256, eval_Ls=(256, 512, 1024), batch=32, log_every=250,
             eval_sets=None, compile_scan=False, ckpt_every=1000, resume=True,
             cfg_overrides=None, supervision="final", _test_interrupt_at=None):
    per_position = supervision == "per_position"
    out_dir = Path(out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    # Use a separate output directory for each schedule and model preset.
    run_name = cell_run_name(arm, seed, lr, train_L, supervision)
    log_path = out_dir / "logs" / f"{run_name}.jsonl"
    ckpt_path = out_dir / "ckpt" / f"{run_name}.pt"

    torch.manual_seed(seed)
    cfg_kw = dict(family=family, use_degree2=use_degree2,
                  input_dim=2, out_dim=1, compile_scan=compile_scan)
    if cfg_overrides:
        cfg_kw.update(cfg_overrides)
    cfg = Step2Config(**cfg_kw)
    model = Backbone(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, steps))
    train_gen = torch.Generator().manual_seed(1234 + seed)
    eval_sets = _union_train_L(eval_sets, train_L, eval_Ls)
    ss_sets = make_eval_sets(tuple(eval_sets), step_std=float(train_L) ** -0.5)
    ckpt_extra = dict(cfg=cfg.to_dict(), arm=arm, family=family,
                      train_L=int(train_L), supervision=supervision,
                      seed=int(seed), lr=float(lr))

    start_step, wall_prev = 0, 0.0
    if resume and ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["opt"])
        train_gen.set_state(payload["train_gen"])
        start_step, wall_prev = payload["step"], payload.get("wall", 0.0)
        import warnings
        with warnings.catch_warnings():        # deliberate sched fast-forward
            warnings.simplefilter("ignore")
            for _ in range(start_step):
                sched.step()
        print(f"  {run_name}: resumed from step {start_step}")

    model.train()
    t0 = time.perf_counter()
    loss_val = float("nan")
    with open(log_path, "a" if start_step else "w") as log:
        for step in range(start_step + 1, steps + 1):
            x, target = make_signed_area_batch(train_gen, batch, train_L,
                                               per_position=per_position)
            pred = model(x.to(device, non_blocking=True))
            task_loss_value = task_loss(pred, target.to(device, non_blocking=True))
            alloc_on = aux_loss_enabled(cfg)
            if alloc_on:
                alloc_loss = model.auxiliary_loss()
                loss = task_loss_value + cfg.alloc_weight * alloc_loss
            else:
                loss = task_loss_value
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_val = loss.item()
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"{run_name}: non-finite loss at {step}")
            if step % log_every == 0 or step == steps:
                alloc_log = ({"task_loss": task_loss_value.item(),
                              "alloc_loss": alloc_loss.item(),
                              **{k: v.item()
                                 for k, v in model.auxiliary_metrics().items()}}
                             if alloc_on else {})
                r2 = eval_r2(model, eval_sets, device)
                r2ss = eval_r2(model, ss_sets, device)
                gates = [b.mixer.gate2.detach() for b in model.blocks
                         if hasattr(b.mixer, "gate2")]
                gstats = ({"gate2": sum(g.abs().mean().item() for g in gates)
                           / len(gates),
                           # mean-abs hides a single live head; ignition is
                           # visible in the max long before the mean moves
                           "gate2_max": max(g.abs().max().item() for g in gates)}
                          if gates else {})
                row = {"step": step, "loss": loss_val,
                       "lr": sched.get_last_lr()[0],
                       **{f"r2_{L}": v for L, v in r2.items()},
                       **{f"r2ss_{L}": v for L, v in r2ss.items()},
                       **gstats, **alloc_log}
                log.write(json.dumps(row) + "\n")
                log.flush()
                ss_msg = " ".join(f"r2ss@{L}={v:+.3f}"
                                  for L, v in r2ss.items() if L != train_L)
                print(f"  {run_name} step {step:5d} loss {loss_val:.5f} "
                      + " ".join(f"r2@{L}={v:+.3f}" for L, v in r2.items())
                      + (f" {ss_msg}" if ss_msg else ""),
                      flush=True)
            if ckpt_every and step % ckpt_every == 0 and step < steps:
                _save_ckpt(ckpt_path, model, opt, train_gen, step,
                           wall_prev + time.perf_counter() - t0, ckpt_extra)
                if _test_interrupt_at and step >= _test_interrupt_at:
                    raise RuntimeError("test interrupt")
    wall = wall_prev + time.perf_counter() - t0

    final_r2 = eval_r2(model, eval_sets, device)
    nan = float("nan")
    append_row(out_dir / "results.csv",
               f"{arm},{family},{use_degree2},{seed},{lr:g},{steps},{params},"
               f"{train_L},{supervision},{final_r2.get(256, nan):.4f},"
               f"{final_r2.get(512, nan):.4f},{final_r2.get(1024, nan):.4f},"
               f"{loss_val:.6f},{wall:.1f}\n")
    # Retain final weights for offline probes.
    _save_ckpt(ckpt_path.with_suffix(".final.pt"), model, opt, train_gen,
               steps, wall, ckpt_extra)
    ckpt_path.unlink(missing_ok=True)
    return final_r2
