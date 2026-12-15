"""Train language models and associative recall tasks with checkpoint resume."""

import json
import math
import os
import time
from pathlib import Path

import torch

from .block import Backbone, param_groups
from .config import Step2Config
from .lm_tasks import LM_TASKS, enwik8_full_split_bpb
from .train import _save_ckpt, append_row, aux_loss_enabled, lr_lambda

LM_CSV_HEADER = ("arm,family,use_degree2,seed,lr,steps,params,task,train_L,"
                 "eval_Ls,m_L1,m_L2,m_L3,final_train_loss,wall_s\n")

LM_DIMS = dict(d_model=256, n_blocks=4, n_heads=8, head_dim=32, key_dim=16,
               gen_width=128)


def state_floats_per_layer(cfg):
    """Independent recurrent floats carried between tokens, per layer
    (DECISION_RULES.md 4.7): H*P*n for the degree-1 state, plus the strict
    upper triangle of the antisymmetric Omega for lambda2k."""
    if cfg.family == "attention":
        return None
    H, P, n = cfg.n_heads, cfg.head_dim, cfg.key_dim
    floats = H * P * n
    if cfg.use_degree2:
        if cfg.deg2_mode != "lambda2k":
            return None
        floats += H * P * n * (n - 1) // 2
    return floats


def write_final_record(out_dir, run_name, record):
    """Per-cell JSON sidecar (results.csv keeps its fixed schema)."""
    path = Path(out_dir) / "final"
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / f"{run_name}.json.tmp{os.getpid()}"
    tmp.write_text(json.dumps(record, indent=1))
    os.replace(tmp, path / f"{run_name}.json")


def lm_append_row(csv_path, line):
    append_row(csv_path, line, LM_CSV_HEADER)


def lm_completed(csv_path):
    import csv as csvmod
    path = Path(csv_path)
    if not path.exists():
        return set()
    with open(path) as f:
        return {(r["arm"], int(r["seed"]), float(r["lr"]), int(r["steps"]),
                 r["task"], int(r["train_L"])) for r in csvmod.DictReader(f)}


@torch.no_grad()
def eval_metric(model, task, eval_sets, device, batch=16):
    model.eval()
    out = {}
    for L, batches in eval_sets.items():
        vals = []
        for x, t in batches:
            pred = model(x.to(device))
            vals.append(task.metric(pred, t.to(device)))
        out[L] = sum(vals) / len(vals)
    model.train()
    return out


def make_lm_eval_sets(task, eval_Ls, n_batches=None, batch=None):
    # STEP2_LM_EVAL_BATCH shrinks eval forward slices for state-heavy
    # variants; total eval sequences stay fixed at 128.
    if batch is None:
        batch = int(os.environ.get("STEP2_LM_EVAL_BATCH", 16))
    if n_batches is None:
        n_batches = 128 // batch
    sets = {}
    for L in eval_Ls:
        gen = torch.Generator().manual_seed(987654 + L)
        sets[L] = [task.make_batch(gen, batch, L, **task.eval_split_kw)
                   for _ in range(n_batches)]
    return sets


def build_optimizer(model, cfg, lr, steps, weight_decay=0.01):
    """AdamW + warmup/cosine. With cfg.freeze_transition_steps=K the
    transition.head parameters get their own groups whose lr is 0 for the
    first K steps (AdamW's decoupled decay is lr-scaled, so they are truly
    pinned; Adam moments still warm up from the grads)."""
    groups = param_groups(model, weight_decay)
    K = cfg.freeze_transition_steps
    if K:
        heads = [blk.mixer.transition.head for blk in model.blocks
                 if hasattr(blk.mixer, "transition")]
        frozen = {id(p) for h in heads for p in h.parameters()}
        extra = []
        for g in groups:
            held = [p for p in g["params"] if id(p) in frozen]
            g["params"] = [p for p in g["params"] if id(p) not in frozen]
            if held:
                extra.append({"params": held, "weight_decay": g["weight_decay"],
                              "frozen_until": K})
        groups += extra
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    lambdas = [(lambda s, K=g.get("frozen_until", 0):
                0.0 if s < K else lr_lambda(s, steps)) for g in groups]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambdas)
    return opt, sched


def run_lm_cell(arm, family, use_degree2, seed, lr, steps, out_dir, device,
                task_name="mqar", train_L=256, eval_Ls=(256, 512, 1024),
                batch=32, log_every=500, cfg_overrides=None, scan_impl="auto",
                gate2_init=0.02, split_norms=True, ckpt_every=1000,
                resume=True, eval_sets=None):
    task = LM_TASKS[task_name]
    out_dir = Path(out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    run_name = f"{arm}_s{seed}_lr{lr:g}_{task_name}_L{train_L}"
    log_path = out_dir / "logs" / f"{run_name}.jsonl"
    ckpt_path = out_dir / "ckpt" / f"{run_name}.pt"

    torch.manual_seed(seed)
    cfg_kw = dict(LM_DIMS, family=family, use_degree2=use_degree2,
                  vocab=task.vocab, input_dim=None, out_dim=task.vocab,
                  scan_impl=scan_impl, scan_fallback="fused", gate2_init=gate2_init,
                  split_norms=split_norms and use_degree2)
    if family == "attention":
        cfg_kw.update(use_degree2=False, split_norms=False, gate2_init=0.0)
    init_from = None
    if cfg_overrides:
        cfg_overrides = dict(cfg_overrides)
        # "init_from": warm-start weights from another cell's checkpoint
        # (e.g. fine-tune a rung-32-trained circuit at rung 96). Fresh
        # optimizer/scheduler; this cell's own resume ckpt takes precedence.
        init_from = cfg_overrides.pop("init_from", None)
        cfg_kw.update(cfg_overrides)
    cfg = Step2Config(**cfg_kw)
    model = Backbone(cfg).to(device)
    # cloud arms: compiled forward (opt-in via STEP2_CLOUD_COMPILE=1); the
    # plain `model` keeps owning state_dict / optimizer / auxiliary losses.
    fwd = model
    if cfg.scan_impl == "cloud":
        from .cloud import compile_model
        fwd = compile_model(model)
    if init_from is not None and not (resume and ckpt_path.exists()):
        payload = torch.load(init_from, map_location="cpu")
        model.load_state_dict(payload["model"])
        print(f"  {run_name}: warm-started from {init_from}", flush=True)
    params = sum(p.numel() for p in model.parameters())
    opt, sched = build_optimizer(model, cfg, lr, steps)
    train_gen = torch.Generator().manual_seed(1234 + seed)
    if eval_sets is None:
        eval_sets = make_lm_eval_sets(task, eval_Ls)

    start_step, wall_prev = 0, 0.0
    if resume and ckpt_path.exists():
        payload = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["opt"])
        train_gen.set_state(payload["train_gen"])
        start_step, wall_prev = payload["step"], payload.get("wall", 0.0)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(start_step):
                sched.step()
        print(f"  {run_name}: resumed from step {start_step}", flush=True)

    if cfg.alloc_mode == "effective" and getattr(task, "read_targets", None) is None:
        raise ValueError(f"task {task_name!r} provides no read targets for "
                         "alloc_mode='effective'")
    # STEP2_LM_STOP_AT=N: save the step-N checkpoint and exit (no final
    # eval / results row) — the fork point for paired continuation runs.
    stop_at = int(os.environ.get("STEP2_LM_STOP_AT", "0") or 0)
    model.train()
    t0 = time.perf_counter()
    loss_val = float("nan")
    with open(log_path, "a" if start_step else "w") as log:
        for step in range(start_step + 1, steps + 1):
            x, target = task.make_batch(train_gen, batch, train_L)
            if cfg.alloc_mode == "effective":
                tg = task.read_targets(x, target)
                model.set_read_targets({k: t.to(device) for k, t in tg.items()})
            pred = fwd(x.to(device))
            task_loss_value = task.loss(pred, target.to(device))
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
                # divergence is a result (DECISION_RULES.md 4.5): record it
                write_final_record(out_dir, run_name, {
                    "arm": arm, "seed": seed, "lr": lr, "steps": steps,
                    "task": task_name, "train_L": train_L, "batch": batch,
                    "params": params, "diverged_at": step})
                raise FloatingPointError(f"{run_name}: non-finite loss @ {step}")
            if step % log_every == 0 or step == steps:
                alloc_log = ({"task_loss": task_loss_value.item(),
                              "alloc_loss": alloc_loss.item(),
                              **{k: v.item()
                                 for k, v in model.auxiliary_metrics().items()}}
                             if alloc_on else {})
                m = eval_metric(fwd, task, eval_sets, device)
                gates = [b.mixer.gate2.detach() for b in model.blocks
                         if hasattr(b.mixer, "gate2")]
                row = {"step": step, "loss": loss_val,
                       "lr": sched.get_last_lr()[0],
                       **{f"{task.metric_name}_{L}": v for L, v in m.items()}}
                if gates:
                    row["gate2_max"] = max(g.abs().max().item() for g in gates)
                row.update(alloc_log)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"  {run_name} step {step:5d} loss {loss_val:.4f} "
                      + " ".join(f"{task.metric_name}@{L}={v:.4f}"
                                 for L, v in m.items()), flush=True)
            if ckpt_every and step % ckpt_every == 0 and step < steps:
                _save_ckpt(ckpt_path, model, opt, train_gen, step,
                           wall_prev + time.perf_counter() - t0)
                if stop_at and step == stop_at:
                    print(f"  {run_name}: stopped at step {step} "
                          f"(STEP2_LM_STOP_AT), checkpoint {ckpt_path}",
                          flush=True)
                    return None
    wall = wall_prev + time.perf_counter() - t0

    final = eval_metric(fwd, task, eval_sets, device)
    ms = [final.get(L, float("nan")) for L in eval_Ls[:3]]
    while len(ms) < 3:
        ms.append(float("nan"))
    lm_append_row(out_dir / "results.csv",
                  f"{arm},{family},{use_degree2},{seed},{lr:g},{steps},{params},"
                  f"{task_name},{train_L},{'/'.join(map(str, eval_Ls))},"
                  f"{ms[0]:.4f},{ms[1]:.4f},{ms[2]:.4f},"
                  f"{loss_val:.6f},{wall:.1f}\n")
    _save_ckpt(ckpt_path.with_suffix(".final.pt"), model, opt, train_gen,
               steps, wall)
    record = {"arm": arm, "seed": seed, "lr": lr, "steps": steps,
              "task": task_name, "train_L": train_L, "batch": batch,
              "params": params,
              "state_floats_per_layer": state_floats_per_layer(cfg),
              "wall_s": round(wall, 1), "final_train_loss": loss_val,
              "resumed_from_step": start_step,
              **{f"{task.metric_name}_{L}": v for L, v in final.items()},
              "config": cfg.to_dict()}
    if device.type == "cuda":
        record["gpu"] = torch.cuda.get_device_name(device)
        record["peak_mem_gb"] = round(
            torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
    if task_name == "enwik8":
        # whole-split bpb (lm_tasks.enwik8_full_split_bpb): val selects the
        # lr and the best arm, test carries the verdict
        for split in ("val", "test"):
            for L in eval_Ls:
                record[f"{split}_bpb_full_{L}"] = enwik8_full_split_bpb(
                    fwd, split, L, device)
    write_final_record(out_dir, run_name, record)
    ckpt_path.unlink(missing_ok=True)
    return final
