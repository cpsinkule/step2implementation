"""Measure per-block write selectivity, retention and query alignment on MQAR.

Compare gradient directions and norms at different pair counts. Pass
--init to inspect a freshly initialized model without a checkpoint.

    python scripts/probe_ignition.py --arm d1-gdn2 --task mqar64v2 --init
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_mqar_errors import build_model, task_layout
from scripts.run_lm import TASK_DEFAULTS
from src.lm_tasks import (
    IGNORE,
    LADDER_KEYS,
    LADDER_NOISE,
    LADDER_VALS,
    LM_TASKS,
    make_mqar_batch,
)
from src.train_lm import make_lm_eval_sets


class Capture:
    def __init__(self, model):
        self.d = defaultdict(dict)
        self.h = []
        for i, blk in enumerate(model.blocks):
            mx = blk.mixer
            H, n, P = mx.cfg.n_heads, mx.cfg.key_dim, mx.cfg.head_dim

            def hook(name, i=i, H=H, n=n, P=P):
                def f(_m, _i, out):
                    if name == "transition":
                        la, w, r = out
                        self.d[i]["alpha"] = la.exp()                 # [B,L,H,n]
                        self.d[i]["r"] = r
                    elif name == "k_proj":
                        k = out.view(out.shape[0], out.shape[1], H, n)
                        self.d[i]["k"] = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3)
                    elif name == "q_proj":
                        self.d[i]["q"] = out.view(out.shape[0], out.shape[1], H, n)
                    elif name == "v_proj":
                        self.d[i]["v"] = out.view(out.shape[0], out.shape[1], H, P)
                    elif name == "write_gate":
                        self.d[i]["gate"] = torch.sigmoid(out).view(
                            out.shape[0], out.shape[1], H, P)
                return f
            for name in ("transition", "k_proj", "q_proj", "v_proj", "write_gate"):
                if hasattr(mx, name):
                    self.h.append(getattr(mx, name).register_forward_hook(hook(name)))

    def close(self):
        for h in self.h:
            h.remove()


def sq_cos(a, b):
    return (a * b).sum(-1).square()


def probe_batch(model, x, t, num_pairs):
    """All circuit scores for one batch. Returns {block: {score: value}}."""
    cap = Capture(model)
    with torch.no_grad():
        logits = model(x)
    cap.close()
    B, L = x.shape
    p = num_pairs
    kpos = torch.arange(0, 2 * p, 2, device=x.device)
    vpos = kpos + 1
    is_pair = torch.zeros(L, dtype=torch.bool, device=x.device)
    is_pair[:2 * p] = True
    qmask = t != IGNORE                                   # [B, L]
    noise = (~is_pair)[None].expand(B, L) & ~qmask
    keys = x[:, kpos]                                     # [B, p]
    out = {}
    for i, d in cap.d.items():
        s = {}
        a = d["alpha"]                                    # [B,L,H,n]
        # (1) write gate selectivity
        if "gate" in d:
            g = d["gate"].mean(-1)                        # [B,L,H]
            s["gate_value_pos"] = g[:, vpos].mean().item()
            s["gate_key_pos"] = g[:, kpos].mean().item()
            s["gate_noise"] = g[noise].mean().item()
            s["gate_query"] = g[qmask].mean().item()
        # (2) decay / retention
        a_step = a.mean(-1)                               # [B,L,H] mean over key dims
        s["alpha_noise"] = a_step[noise].mean().item()
        s["alpha_value_pos"] = a_step[:, vpos].mean().item()
        s["alpha_query"] = a_step[qmask].mean().item()
        # retention of the FIRST pair over the rest of the write block and
        # to the median query position: exp(sum log alpha), mean over dims
        la = a.clamp_min(1e-30).log()
        s["retain_first_pair_over_writes"] = la[:, 2:2 * p].sum(1).exp().mean().item()
        qpos_med = int(qmask.float().argmax(1).float().median().item())
        s["retain_first_pair_to_first_query"] = la[:, 2:qpos_med].sum(1).exp().mean().item()
        # erase strength along the written key at value positions
        s["erase_b_value_pos"] = (d["r"][:, vpos] * d["k"][:, vpos]).sum(-1).mean().item()
        # (3) prev-token routing: address at the VALUE position encodes the key token
        kv = d["k"][:, vpos]                              # [B,p,H,n]
        same = keys[:, :, None, None] == keys[None, None, :, :]   # [B,p,B,p]
        c2 = torch.einsum("bphn,cqhn->bpcqh", kv, kv).square().mean(-1)               # [B,p,B,p]
        offseq = ~torch.eye(B, dtype=torch.bool, device=x.device)[:, None, :, None]
        same_m = same & offseq
        diff_m = (~same) & offseq
        s["route_key_identity_at_value_pos"] = (
            c2[same_m].mean().item() - c2[diff_m].mean().item()) if same_m.any() else float("nan")
        kk = d["k"][:, kpos]
        c2k = torch.einsum("bphn,cqhn->bpcqh", kk, kk).square().mean(-1)
        s["key_identity_at_key_pos"] = (
            c2k[same_m].mean().item() - c2k[diff_m].mean().item()) if same_m.any() else float("nan")
        # (4) read alignment: query q vs the target pair's written address
        q = d["q"]
        qn = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        tgt_hits, other_hits, tgt_hits_k, other_hits_k = [], [], [], []
        for b in range(B):
            qp = qmask[b].nonzero().flatten()
            key_list = keys[b].tolist()
            idx = torch.tensor([key_list.index(int(x[b, j])) for j in qp], device=x.device)
            al = sq_cos(qn[b, qp][:, None], kv[b][None])          # [nq, p, H]
            alk = sq_cos(qn[b, qp][:, None], kk[b][None])
            hit = al[torch.arange(len(qp)), idx]                  # [nq, H]
            hitk = alk[torch.arange(len(qp)), idx]
            tgt_hits.append(hit.mean())
            other_hits.append((al.sum(1) - hit).mean() / (p - 1))
            tgt_hits_k.append(hitk.mean())
            other_hits_k.append((alk.sum(1) - hitk).mean() / (p - 1))
        s["read_align_target_vs_others_value_pos"] = (
            torch.stack(tgt_hits).mean() - torch.stack(other_hits).mean()).item()
        s["read_align_target_vs_others_key_pos"] = (
            torch.stack(tgt_hits_k).mean() - torch.stack(other_hits_k).mean()).item()
        out[i] = s
    probs = logits.softmax(-1)[qmask]
    out["output"] = {
        "acc": (logits.argmax(-1)[qmask] == t[qmask]).float().mean().item(),
        "entropy": (-(probs * (probs + 1e-12).log()).sum(-1)).mean().item(),
    }
    return out


def grad_vs_load(model, task, device, loads=(8, 16, 32, 64, 96), n_batches=2):
    """Task-loss gradient at different pair counts (16 queries, ladder vocab)."""
    model.train()
    groups = {"embed": "embed", "k_proj": "k_proj", "q_proj": "q_proj",
              "v_proj": "v_proj", "write_gate": "write_gate",
              "transition": "transition", "ffn": "ffn", "head": "head."}
    grads = {}
    for p in loads:
        acc = None
        for b in range(n_batches):
            gen = torch.Generator().manual_seed(777 + b)
            x, t = make_mqar_batch(gen, 32, 512, device, num_pairs=p,
                                   n_keys=LADDER_KEYS, n_vals=LADDER_VALS,
                                   n_noise=LADDER_NOISE, num_queries=16)
            model.zero_grad(set_to_none=True)
            task.loss(model(x), t).backward()
            g = torch.cat([pp.grad.flatten() for _, pp in model.named_parameters()
                           if pp.grad is not None])
            acc = g if acc is None else acc + g
        grads[p] = acc / n_batches
    names = [n for n, pp in model.named_parameters() if pp.grad is not None]
    sizes = [pp.numel() for n, pp in model.named_parameters() if pp.grad is not None]
    ref = grads[loads[0]]
    rows = {}
    for p in loads:
        g = grads[p]
        row = {"norm": g.norm().item(),
               "cos_vs_p%d" % loads[0]: torch.dot(g, ref).item() / (g.norm() * ref.norm() + 1e-12).item()}
        off = 0
        gnorm = defaultdict(float)
        for n, sz in zip(names, sizes):
            seg = g[off:off + sz]
            off += sz
            for tag, pat in groups.items():
                if pat in n:
                    gnorm[tag] += seg.norm().item() ** 2
        row.update({f"norm_{k}": v ** 0.5 for k, v in gnorm.items()})
        rows[p] = row
    model.zero_grad(set_to_none=True)
    model.eval()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--task", required=True, choices=list(LM_TASKS))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--init", action="store_true", help="probe the fresh init instead")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results_ladder")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    task = LM_TASKS[args.task]
    train_L = TASK_DEFAULTS[args.task]["train_L"]
    run_name = f"{args.arm}_s{args.seed}_lr{args.lr:g}_{args.task}_L{train_L}"
    device = torch.device(args.device)
    model, cfg = build_model(args.arm, task, device)
    step = 0
    if not args.init:
        out = Path(args.out)
        ckpt = Path(args.ckpt) if args.ckpt else out / "ckpt" / f"{run_name}.final.pt"
        if not ckpt.exists():
            ckpt = out / "ckpt" / f"{run_name}.pt"
        payload = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(payload["model"])
        step = payload.get("step", "final")
    model.eval()
    num_pairs, _, _ = task_layout(args.task, task)
    L = TASK_DEFAULTS[args.task]["eval_Ls"][0]
    batches = make_lm_eval_sets(task, (L,), n_batches=4, batch=16)[L]
    agg = defaultdict(lambda: defaultdict(list))
    for x, t in batches:
        r = probe_batch(model, x.to(device), t.to(device), num_pairs)
        for blk, d in r.items():
            for k, v in d.items():
                agg[blk][k].append(v)
    res = {blk: {k: float(torch.tensor(v).nanmean()) for k, v in d.items()}
           for blk, d in agg.items()}
    gl = grad_vs_load(model, task, device)
    tag = args.tag or ("init" if args.init else f"step{step}")
    report = {"run": run_name, "tag": tag, "step": step, "num_pairs": num_pairs,
              "probes": {str(k): v for k, v in res.items()}, "grad_vs_load": gl}
    (Path(args.out) / "probe").mkdir(parents=True, exist_ok=True)
    jp = Path(args.out) / "probe" / f"{run_name}.{tag}.json"
    jp.write_text(json.dumps(report, indent=2))

    o = res["output"]
    print(f"{run_name} [{tag}] pairs={num_pairs} acc={o['acc']:.3f} H={o['entropy']:.2f}")
    keys = ["gate_value_pos", "gate_noise", "alpha_noise", "alpha_value_pos",
            "retain_first_pair_over_writes", "retain_first_pair_to_first_query",
            "erase_b_value_pos", "route_key_identity_at_value_pos",
            "key_identity_at_key_pos", "read_align_target_vs_others_value_pos",
            "read_align_target_vs_others_key_pos"]
    short = ["gate@v", "gate@noise", "alpha@noise", "alpha@v", "retain(writes)",
             "retain(->query)", "erase@v", "route k->v", "k-id@k", "read(v)", "read(k)"]
    print("  block " + " ".join(f"{s:>14s}" for s in short))
    for blk in sorted(k for k in res if k != "output"):
        print(f"  {blk:5d} " + " ".join(f"{res[blk].get(k, float('nan')):14.4f}" for k in keys))
    print("  gradient vs load (task loss, 16 queries):")
    print("   pairs   |g|     cos(g,g8)   k_proj   q_proj   v_proj   wgate   transition   embed")
    for p, r in gl.items():
        print(f"   {p:5d} {r['norm']:8.4f} {r['cos_vs_p8']:9.3f}  {r['norm_k_proj']:8.4f} {r['norm_q_proj']:8.4f} "
              f"{r['norm_v_proj']:8.4f} {r['norm_write_gate']:8.4f} {r['norm_transition']:10.4f} {r['norm_embed']:8.4f}")
    print(f"  wrote {jp}")


if __name__ == "__main__":
    main()
