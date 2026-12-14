"""Classify MQAR errors and measure address overlap at key and value positions.

A collision predicts another stored value. A stray prediction is an
unstored value, and a non-value prediction is a key or noise token.
Report errors by write order and query distance alongside the per-block
correlation between key overlap and value similarity.

    python scripts/diagnose_mqar_errors.py --arm d1-gdn2 --task mqar64v2
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_lm import ARMS, TASK_DEFAULTS
from src.block import Backbone
from src.config import Step2Config
from src.lm_tasks import (
    BIG_KEYS,
    IGNORE,
    LADDER_KEYS,
    LADDER_NOISE,
    LADDER_VALS,
    LM_TASKS,
    MQAR_KEYS,
    MQAR_PAIRS,
    MQAR_VALS,
)
from src.train_lm import LM_DIMS, make_lm_eval_sets


def build_model(arm, task, device):
    """Rebuild exactly as run_lm_cell does (minus training-only state)."""
    row = next((a for a in ARMS if a[0] == arm), None)
    if row is None:
        raise SystemExit(f"unknown arm {arm!r}")
    _, family, deg2, overrides = row
    cfg_kw = dict(LM_DIMS, family=family, use_degree2=deg2, vocab=task.vocab,
                  input_dim=None, out_dim=task.vocab, scan_impl="fused",
                  gate2_init=0.02, split_norms=deg2)
    if family == "attention":
        cfg_kw.update(use_degree2=False, split_norms=False, gate2_init=0.0)
    if overrides:
        overrides = dict(overrides)
        overrides.pop("init_from", None)
        cfg_kw.update(overrides)
    cfg = Step2Config(**cfg_kw)
    return Backbone(cfg).to(device), cfg


def task_layout(task_name, task):
    m = re.match(r"mqar(\d+)", task_name)
    num_pairs = int(m.group(1)) if m else MQAR_PAIRS
    if task.vocab == LADDER_KEYS + LADDER_VALS + LADDER_NOISE:
        return num_pairs, LADDER_KEYS, LADDER_VALS
    if task.vocab == BIG_KEYS + LADDER_VALS + LADDER_NOISE:
        return num_pairs, BIG_KEYS, LADDER_VALS
    return num_pairs, MQAR_KEYS, MQAR_VALS


class Capture:
    """Forward hooks that reconstruct the mixer's normalized k and gated v."""

    def __init__(self, model):
        self.k, self.v, self.handles = {}, {}, []
        for i, blk in enumerate(model.blocks):
            mx = blk.mixer
            if not hasattr(mx, "k_proj"):
                continue
            H, n, P = mx.cfg.n_heads, mx.cfg.key_dim, mx.cfg.head_dim
            raw = {}

            def k_hook(_m, _i, out, i=i, H=H, n=n):
                k = out.view(out.shape[0], out.shape[1], H, n)
                self.k[i] = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)

            def v_hook(_m, _i, out, i=i, raw=raw, H=H, P=P):
                raw["v"] = out.view(out.shape[0], out.shape[1], H, P)
                self.v[i] = raw["v"]  # overwritten by gate hook if present

            def g_hook(_m, _i, out, i=i, raw=raw, H=H, P=P):
                gate = torch.sigmoid(out).view(out.shape[0], out.shape[1], H, P)
                self.v[i] = raw["v"] * gate

            self.handles.append(mx.k_proj.register_forward_hook(k_hook))
            self.handles.append(mx.v_proj.register_forward_hook(v_hook))
            if hasattr(mx, "write_gate"):
                # write_gate runs after v_proj in Step2Mixer.forward
                self.handles.append(mx.write_gate.register_forward_hook(g_hook))

    def close(self):
        for h in self.handles:
            h.remove()


def quartile(x, n):
    return min(3, int(4 * x / max(n, 1)))


def error_decomposition(model, task, eval_sets, device, num_pairs, n_keys,
                        n_vals):
    out = {}
    for L, batches in eval_sets.items():
        counts = defaultdict(int)
        by_order = defaultdict(lambda: [0, 0])   # quartile -> [correct, total]
        by_gap = defaultdict(lambda: [0, 0])
        coll_by_order = defaultdict(int)
        chance_num, chance_den = 0.0, 0
        ent_sum, p_correct_sum, p_stored_sum, nq = 0.0, 0.0, 0.0, 0
        for x, t in batches:
            x, t = x.to(device), t.to(device)
            logits = model(x)
            probs = logits.softmax(-1)
            pred = logits.argmax(-1)
            keys = x[:, 0:2 * num_pairs:2]
            vals = x[:, 1:2 * num_pairs + 1:2]
            B = x.shape[0]
            for b in range(B):
                stored = set(vals[b].tolist())
                chance_num += len(stored) / n_vals
                chance_den += 1
                qpos = (t[b] != IGNORE).nonzero().flatten().tolist()
                key_list = keys[b].tolist()
                for q in qpos:
                    tgt, p = int(t[b, q]), int(pred[b, q])
                    i = key_list.index(int(x[b, q]))
                    gap = q - (2 * i + 1)
                    oq, gq = quartile(i, num_pairs), quartile(gap, L)
                    by_order[oq][1] += 1
                    by_gap[gq][1] += 1
                    pr = probs[b, q]
                    ent_sum += float(-(pr * (pr + 1e-12).log()).sum())
                    p_correct_sum += float(pr[tgt])
                    p_stored_sum += float(pr[list(stored)].sum())
                    nq += 1
                    if p == tgt:
                        counts["correct"] += 1
                        by_order[oq][0] += 1
                        by_gap[gq][0] += 1
                    elif p in stored:
                        counts["collision"] += 1
                        coll_by_order[oq] += 1
                    elif n_keys <= p < n_keys + n_vals:
                        counts["stray"] += 1
                    else:
                        counts["non_value"] += 1
        total = sum(counts.values())
        errors = total - counts["correct"]
        out[L] = {
            "n_queries": total,
            "acc": counts["correct"] / total,
            "error_shares": {k: counts[k] / max(errors, 1)
                             for k in ("collision", "stray", "non_value")},
            "collision_rate": counts["collision"] / total,
            "chance_collision_share": chance_num / max(chance_den, 1),
            "acc_by_write_order_quartile": [
                by_order[q][0] / max(by_order[q][1], 1) for q in range(4)],
            "acc_by_gap_quartile": [
                by_gap[q][0] / max(by_gap[q][1], 1) for q in range(4)],
            "collision_rate_by_write_order_quartile": [
                coll_by_order[q] / max(by_order[q][1], 1) for q in range(4)],
            "mean_entropy": ent_sum / max(nq, 1),
            "mean_p_correct": p_correct_sum / max(nq, 1),
            "mean_p_stored_values": p_stored_sum / max(nq, 1),
        }
    return out


def pair_geometry(k, v, vals):
    """k: [B, p, H, n], v: [B, p, H, P], vals: [B, p] value tokens."""
    B, p, H, _ = k.shape
    kh, vh = k.transpose(1, 2), v.transpose(1, 2)              # [B, H, p, .]
    vh = vh / (vh.norm(dim=-1, keepdim=True) + 1e-6)
    addr = torch.matmul(kh, kh.transpose(-1, -2)).square()      # [B, H, p, p]
    safe = torch.matmul(vh, vh.transpose(-1, -2)).clamp_min(0).square()
    off = ~torch.eye(p, dtype=torch.bool, device=k.device)
    same = (vals[:, :, None] == vals[:, None, :])               # [B, p, p]
    same = same[:, None].expand(B, H, p, p) & off
    diff = (~same) & off
    a, c = addr[..., off], safe[..., off]
    a_c = torch.stack([a.flatten(), c.flatten()])
    corr = torch.corrcoef(a_c)[0, 1] if a.numel() > 1 else torch.tensor(0.)
    return {
        "key_overlap": a.mean().item(),
        "safe_overlap": c.mean().item(),
        "collision": (a * (1 - c)).mean().item(),
        "fragmentation": ((1 - a) * c).mean().item(),
        "corr_addr_safe": corr.item(),
        "overlap_same_value": (addr[same].mean().item()
                               if same.any() else float("nan")),
        "overlap_diff_value": addr[diff].mean().item(),
        "n_same_value_pairs_per_seq": same.sum().item() / (B * H),
    }


def geometry(model, eval_L_batches, device, num_pairs):
    cap = Capture(model)
    acc = defaultdict(lambda: defaultdict(list))
    try:
        for x, _t in eval_L_batches:
            x = x.to(device)
            cap.k.clear()
            cap.v.clear()
            model(x)
            vals = x[:, 1:2 * num_pairs + 1:2]
            for i in sorted(cap.k):
                k, v = cap.k[i], cap.v[i]
                for site, sl in (("value_pos", slice(1, 2 * num_pairs + 1, 2)),
                                 ("key_pos", slice(0, 2 * num_pairs, 2))):
                    g = pair_geometry(k[:, sl], v[:, sl], vals)
                    for kk, vv in g.items():
                        acc[f"block{i}/{site}"][kk].append(vv)
    finally:
        cap.close()
    return {blk: {kk: float(torch.tensor(vv).nanmean()) for kk, vv in d.items()}
            for blk, d in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--task", required=True, choices=list(LM_TASKS))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-l", type=int, default=None)
    ap.add_argument("--out", default="results_ladder")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    task = LM_TASKS[args.task]
    defaults = TASK_DEFAULTS[args.task]
    train_L = args.train_l or defaults["train_L"]
    eval_Ls = defaults["eval_Ls"]
    run_name = f"{args.arm}_s{args.seed}_lr{args.lr:g}_{args.task}_L{train_L}"
    out = Path(args.out)
    ckpt = Path(args.ckpt) if args.ckpt else out / "ckpt" / f"{run_name}.final.pt"
    if not ckpt.exists():
        alt = out / "ckpt" / f"{run_name}.pt"
        if alt.exists():
            ckpt = alt
        else:
            raise SystemExit(f"no checkpoint at {ckpt} (or {alt})")

    device = torch.device(args.device)
    model, cfg = build_model(args.arm, task, device)
    payload = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(payload["model"])
    model.eval()
    step = payload.get("step", "final")
    num_pairs, n_keys, n_vals = task_layout(args.task, task)

    eval_sets = make_lm_eval_sets(task, eval_Ls, batch=args.batch)
    with torch.no_grad():
        errs = error_decomposition(model, task, eval_sets, device, num_pairs,
                                   n_keys, n_vals)
        geo = geometry(model, eval_sets[eval_Ls[0]], device, num_pairs)

    report = {"run": run_name, "ckpt": str(ckpt), "step": step,
              "num_pairs": num_pairs, "alloc_mode": cfg.alloc_mode,
              "errors": {str(L): v for L, v in errs.items()},
              "geometry_L%d" % eval_Ls[0]: geo}
    (out / "diag").mkdir(parents=True, exist_ok=True)
    jpath = out / "diag" / f"{run_name}.json"
    jpath.write_text(json.dumps(report, indent=2))

    print(f"{run_name}  ckpt={ckpt.name}  step={step}  pairs={num_pairs}")
    for L, e in errs.items():
        s = e["error_shares"]
        print(f"  L={L:5d} acc={e['acc']:.3f}  errors: collision={s['collision']:.2f} "
              f"(chance {e['chance_collision_share']:.2f}) stray={s['stray']:.2f} "
              f"non_value={s['non_value']:.2f}  H={e['mean_entropy']:.2f} "
              f"p_correct={e['mean_p_correct']:.2f} p_stored={e['mean_p_stored_values']:.2f}")
        print(f"          acc by write-order Q1..Q4 "
              f"{' '.join(f'{a:.2f}' for a in e['acc_by_write_order_quartile'])}"
              f"   by gap Q1..Q4 "
              f"{' '.join(f'{a:.2f}' for a in e['acc_by_gap_quartile'])}")
    print(f"  address geometry among co-stored pairs (L={eval_Ls[0]}):")
    print("    block/site        overlap  same-val  diff-val  collision  frag   corr(a,c)")
    for blk, g in geo.items():
        print(f"    {blk:17s} {g['key_overlap']:.3f}    {g['overlap_same_value']:.3f}"
              f"     {g['overlap_diff_value']:.3f}     {g['collision']:.3f}    "
              f"{g['fragmentation']:.3f}   {g['corr_addr_safe']:+.3f}")
    print(f"  wrote {jpath}")


if __name__ == "__main__":
    main()
