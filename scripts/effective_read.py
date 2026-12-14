"""Effective vs raw read geometry of a trained delta-rule model on MQAR.

A write v_j ⊗ k_j made at position j does not sit in the state as written:
every later transition G_ℓ = (I + w_ℓ r_ℓᵀ) diag(α_ℓ) (gdn2: w = -k,
r = b⊙k) acts on its address. The coefficient with which the query at t
actually reads the write at j is therefore

    R_eff[t, j] = q_tᵀ G_t G_{t-1} ⋯ G_{j+1} k_j
               = (G_{j+1}ᵀ ⋯ G_tᵀ q_t) · k_j,

and the state readout decomposes exactly as  y_t = Σ_{j≤t} R_eff[t, j] v_j
(this identity is checked against the model's own scan output). The raw
pairing R_raw[t, j] = q_t · k_j is what the read-side allocation loss
regularizes; this script measures whether the two agree.

For every MQAR query t the writes j ≤ t are classified from the task
labels: the correct pair's value position (the write that carries the
answer) and key position; other pairs' value positions with the same
answer token (safe) or a different one (harmful); other pairs' key
positions; noise positions; earlier queries; the query position itself.
Per block (mean over heads, plus the most selective head) it reports
E|R| per class for raw and effective reads and the selectivity ratios

    rho = E|R_harmful| / E|R_correct|          (lower = more selective).

  python scripts/effective_read.py --arm d1-gdn2-cloud --task mqar96 \
      --seed 0 --out results_pub
  python scripts/effective_read.py --arm d1-gdn2-read-cloud --task mqar96 \
      --ckpt results_pub/ckpt/d1-gdn2-read-cloud_s0_lr0.001_mqar96_L512.pt
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.block as block_mod
from scripts.diagnose_mqar_errors import build_model, task_layout
from scripts.run_lm import TASK_DEFAULTS
from src.effective import transport_reads
from src.lm_tasks import IGNORE, LM_TASKS
from src.train_lm import make_lm_eval_sets

CLASSES = ("correct_v", "correct_k", "safe_v", "harm_v", "other_k",
           "noise", "prev_q", "self")


class ScanTap:
    """Records every scan() call's head-folded inputs and y1 output."""

    def __init__(self):
        self.calls = []
        self._orig = block_mod.scan

    def __enter__(self):
        def tapped(log_alpha, w, r, k, v, q, *a, **kw):
            out = self._orig(log_alpha, w, r, k, v, q, *a, **kw)
            self.calls.append(dict(log_alpha=log_alpha, w=w, r=r, k=k, v=v,
                                   q=q, y1=out[0]))
            return out
        block_mod.scan = tapped
        return self

    def __exit__(self, *exc):
        block_mod.scan = self._orig


def effective_reads(log_alpha, w, r, k, q):
    """R_eff[b, t, j] = q_tᵀ G_t ⋯ G_{j+1} k_j for all j ≤ t (zero above the
    diagonal). Backward transport of the query covector: at step ℓ the
    write at ℓ is read with the current pulled-back queries, then
    G_ℓᵀ u = α_ℓ ⊙ (u + r_ℓ (w_ℓ · u)) is applied for the next step down."""
    BH, L, n = k.shape
    alpha = log_alpha.exp()
    U = q.clone()                                   # [BH, L(t), n]
    R = q.new_zeros(BH, L, L)
    tpos = torch.arange(L, device=q.device)[None, :, None]
    for ell in range(L - 1, -1, -1):
        R[:, :, ell] = (U * k[:, ell, None, :]).sum(-1)
        Un = U
        if w is not None:
            wu = (U * w[:, ell, None, :]).sum(-1, keepdim=True)
            Un = U + wu * r[:, ell, None, :]
        Un = Un * alpha[:, ell, None, :]
        # only queries at t >= ell have G_ell between them and earlier writes
        U = torch.where(tpos >= ell, Un, U)
    return R.tril()


def classify(x, target, num_pairs, n_keys):
    """[B, L(t), L(j)] int class ids (−1 = not a (query, prior write) pair)."""
    B, L = x.shape
    dev = x.device
    cid = torch.full((B, L, L), -1, dtype=torch.long, device=dev)
    keys = x[:, 0:2 * num_pairs:2]                  # [B, P]
    vals = x[:, 1:2 * num_pairs + 1:2]
    is_q = target != IGNORE
    pos = torch.arange(L, device=dev)
    for b in range(B):
        qpos = pos[is_q[b]]
        for t in qpos.tolist():
            m_star = (keys[b] == x[b, t]).nonzero()
            if m_star.numel() != 1:
                continue
            m_star = m_star.item()
            row = cid[b, t]
            js = pos[: t + 1]
            row[js[js >= 2 * num_pairs]] = CLASSES.index("noise")
            prev = js[(js >= 2 * num_pairs) & is_q[b, : t + 1]]
            row[prev] = CLASSES.index("prev_q")
            vpos = 1 + 2 * torch.arange(num_pairs, device=dev)
            same = vals[b] == target[b, t]
            row[vpos[same]] = CLASSES.index("safe_v")
            row[vpos[~same]] = CLASSES.index("harm_v")
            row[vpos - 1] = CLASSES.index("other_k")
            row[2 * m_star + 1] = CLASSES.index("correct_v")
            row[2 * m_star] = CLASSES.index("correct_k")
            row[t] = CLASSES.index("self")
    return cid


def summarize(model, batches, num_pairs, n_keys, device, args_ref=False):
    H = model.blocks[0].mixer.H
    sums = defaultdict(lambda: defaultdict(float))   # (blk, head, kind, cls)
    counts = defaultdict(float)
    recon = defaultdict(list)
    for x, target in batches:
        x, target = x.to(device), target.to(device)
        with ScanTap() as tap, torch.no_grad():
            model(x)
        B, L = x.shape
        cid = classify(x, target, num_pairs, n_keys)          # [B, L, L]
        cid_h = cid.repeat_interleave(H, 0)                    # [B*H, L, L]
        for bi, c in enumerate(tap.calls):
            R_eff = (transport_reads(c["log_alpha"], c["w"], c["r"], c["k"],
                                     c["q"], chunk=32) if not args_ref else
                     effective_reads(c["log_alpha"], c["w"], c["r"], c["k"],
                                     c["q"]))
            R_raw = torch.matmul(c["q"], c["k"].transpose(1, 2)).tril()
            y_rec = torch.matmul(R_eff, c["v"])
            err = ((y_rec - c["y1"]).norm() / c["y1"].norm().clamp_min(1e-9))
            recon[bi].append(err.item())
            vnorm = c["v"].norm(dim=-1)                        # [BH, j]
            # interference vector eta_t = sum_{harmful j} R_eff[t,j] v_j vs
            # the correct contribution, at query rows
            mh = (cid_h == CLASSES.index("harm_v")).to(R_eff.dtype)
            mc = (cid_h == CLASSES.index("correct_v")).to(R_eff.dtype)
            eta = torch.matmul(R_eff * mh, c["v"]).norm(dim=-1)   # [BH, t]
            sig = torch.matmul(R_eff * mc, c["v"]).norm(dim=-1)
            qrow = mc.sum(-1) > 0
            for h in range(H):
                sel = qrow[h::H]
                sums[(bi, h, "eff", "eta")]["abs"] += eta[h::H][sel].sum().item()
                sums[(bi, h, "eff", "sig")]["abs"] += sig[h::H][sel].sum().item()
                counts[(bi, h, "interf")] += sel.sum().item()
            for kind, R in (("raw", R_raw), ("eff", R_eff)):
                A = R.abs()
                W = A * vnorm[:, None, :]                      # |R|·‖v_j‖
                for ci, cname in enumerate(CLASSES):
                    m = (cid_h == ci)
                    for h in range(H):
                        mh = m[h::H]
                        sums[(bi, h, kind, cname)]["abs"] += A[h::H][mh].sum().item()
                        sums[(bi, h, kind, cname)]["mass"] += W[h::H][mh].sum().item()
                        if kind == "raw":
                            counts[(bi, h, cname)] += mh.sum().item()
    n_blocks = len(recon)
    out = {"recon_rel_err": {b: max(v) for b, v in recon.items()}, "blocks": {}}
    for bi in range(n_blocks):
        blk = {"heads": []}
        for h in range(H):
            hd = {}
            for kind in ("raw", "eff"):
                for cname in CLASSES:
                    n = max(counts[(bi, h, cname)], 1.0)
                    hd[f"{kind}_{cname}"] = sums[(bi, h, kind, cname)]["abs"] / n
                    hd[f"{kind}_{cname}_mass"] = sums[(bi, h, kind, cname)]["mass"] / n
                hd[f"rho_{kind}"] = hd[f"{kind}_harm_v"] / max(hd[f"{kind}_correct_v"], 1e-9)
            nqh = max(counts[(bi, h, "interf")], 1.0)
            hd["eta_norm"] = sums[(bi, h, "eff", "eta")]["abs"] / nqh
            hd["sig_norm"] = sums[(bi, h, "eff", "sig")]["abs"] / nqh
            hd["interf"] = hd["eta_norm"] / max(hd["sig_norm"], 1e-9)
            hd["mass_ratio"] = hd["eff_harm_v_mass"] / max(hd["eff_correct_v_mass"], 1e-9)
            blk["heads"].append(hd)
        # block row: head-mean of the E|.| quantities, ratios of those means
        blk["mean"] = {k: sum(hd[k] for hd in blk["heads"]) / H
                       for k in blk["heads"][0]}
        m = blk["mean"]
        for kind in ("raw", "eff"):
            m[f"rho_{kind}"] = m[f"{kind}_harm_v"] / max(m[f"{kind}_correct_v"], 1e-9)
        m["mass_ratio"] = m["eff_harm_v_mass"] / max(m["eff_correct_v_mass"], 1e-9)
        m["interf"] = m["eta_norm"] / max(m["sig_norm"], 1e-9)
        blk["best_head"] = min(range(H), key=lambda h: blk["heads"][h]["rho_eff"])
        out["blocks"][bi] = blk
    return out


def print_report(res, tag):
    print(f"== {tag}")
    for bi, blk in res["blocks"].items():
        m, bh = blk["mean"], blk["heads"][blk["best_head"]]
        print(f"  block {bi}  (readout reconstruction rel err "
              f"{res['recon_rel_err'][bi]:.1e})")
        print(f"    {'class':<10} {'raw E|R|':>9} {'eff E|R|':>9} "
              f"{'eff |R|·‖v‖':>12} | best head {blk['best_head']}: "
              f"{'raw':>7} {'eff':>7}")
        for cname in CLASSES:
            print(f"    {cname:<10} {m['raw_' + cname]:9.4f} "
                  f"{m['eff_' + cname]:9.4f} {m['eff_' + cname + '_mass']:12.4f} | "
                  f"{bh['raw_' + cname]:18.4f} {bh['eff_' + cname]:7.4f}")
        print(f"    rho_raw {m['rho_raw']:.3f}  rho_eff {m['rho_eff']:.3f}  "
              f"mass_ratio {m['mass_ratio']:.3f}  interf |eta|/|R*v*| {m['interf']:.3f}"
              f"   | best head rho_raw {bh['rho_raw']:.3f} rho_eff {bh['rho_eff']:.3f}"
              f" interf {bh['interf']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--task", required=True, choices=list(LM_TASKS))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results_pub")
    ap.add_argument("--L", type=int, default=None)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--reference", action="store_true",
                    help="use the L-step loop instead of the chunked transport")
    args = ap.parse_args()

    task = LM_TASKS[args.task]
    train_L = TASK_DEFAULTS[args.task]["train_L"]
    run_name = f"{args.arm}_s{args.seed}_lr{args.lr:g}_{args.task}_L{train_L}"
    device = torch.device(args.device)
    model, cfg = build_model(args.arm, task, device)
    out = Path(args.out)
    ckpt = Path(args.ckpt) if args.ckpt else out / "ckpt" / f"{run_name}.final.pt"
    if not ckpt.exists():
        ckpt = out / "ckpt" / f"{run_name}.pt"
    payload = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(payload["model"])
    step = payload.get("step", "final")
    model.eval()
    num_pairs, n_keys, _ = task_layout(args.task, task)
    L = args.L or TASK_DEFAULTS[args.task]["eval_Ls"][0]
    batches = make_lm_eval_sets(task, (L,), n_batches=args.batches,
                                batch=args.batch)[L]
    res = summarize(model, batches, num_pairs, n_keys, device, args.reference)
    res.update(run=run_name, step=step, L=L, ckpt=str(ckpt))
    tag = f"{run_name} step {step} L {L}"
    print_report(res, tag)
    od = out / "effective_read"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{run_name}_L{L}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
