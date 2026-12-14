"""Rank statistics of the recurrent state S (per head: head_dim x key_dim).

For each eval sequence the degree-1 state is rebuilt with scan_reference
at chosen positions (default: end of the MQAR write region 2P-1, i.e. all
pairs stored, and the last position) from the exact tensors the block
feeds its scan. Per block/head it reports the singular spectrum summaries

    eff_rank   = exp(H(sigma_i^2 / sum sigma^2))   (Roy-Vetterli, <= key_dim)
    stable_rank = sum sigma^2 / sigma_1^2
    num_rank   = #{i : sigma_i > tol * sigma_1}
    top1_share = sigma_1^2 / sum sigma^2

averaged over sequences, plus the mean spectrum. key_dim=16 caps every
rank at 16; the question is how much of the address space a trained
model actually occupies under a 256-write load.

  python scripts/state_rank.py --arm d1-gdn2-ctl-cloud --task mqar256b --seed 4 \\
      --ckpt results_pub/ckpt/d1-gdn2-ctl-cloud_s4_lr0.001_mqar256b_L1024.step20000.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_mqar_errors import build_model, task_layout
from scripts.effective_read import ScanTap
from scripts.run_lm import TASK_DEFAULTS
from src.lm_tasks import LM_TASKS
from src.scan import scan_reference
from src.train_lm import make_lm_eval_sets


def state_at(c, t):
    """Degree-1 state after position t (inclusive): [BH, P, n]."""
    sl = slice(0, t + 1)
    w = None if c["w"] is None else c["w"][:, sl]
    r = None if c["r"] is None else c["r"][:, sl]
    _, _, (S1, _) = scan_reference(c["log_alpha"][:, sl], w, r, c["k"][:, sl],
                                   c["v"][:, sl], c["q"][:, sl])
    return S1


def spectrum_stats(S, tol=1e-2):
    """S: [BH, P, n] -> dict of [BH] tensors + [BH, n] singular values."""
    sv = torch.linalg.svdvals(S.float())                     # [BH, min(P,n)]
    p = sv.square()
    tot = p.sum(-1).clamp_min(1e-12)
    pn = p / tot[:, None]
    ent = -(pn * (pn + 1e-12).log()).sum(-1)
    return {
        "eff_rank": ent.exp(),
        "stable_rank": tot / p[:, 0].clamp_min(1e-12),
        "num_rank": (sv > tol * sv[:, :1]).sum(-1).float(),
        "top1_share": pn[:, 0],
        "fro_norm": tot.sqrt(),
    }, sv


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
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--positions", nargs="*", type=int, default=None,
                    help="positions to snapshot (default: 2P-1 and L-1)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    task = LM_TASKS[args.task]
    train_L = TASK_DEFAULTS[args.task]["train_L"]
    run_name = f"{args.arm}_s{args.seed}_lr{args.lr:g}_{args.task}_L{train_L}"
    device = torch.device(args.device)
    model, cfg = build_model(args.arm, task, device)
    out = Path(args.out)
    ckpt = Path(args.ckpt) if args.ckpt else out / "ckpt" / f"{run_name}.final.pt"
    payload = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(payload["model"])
    step = payload.get("step", "final")
    model.eval()
    num_pairs, _, _ = task_layout(args.task, task)
    L = args.L or TASK_DEFAULTS[args.task]["eval_Ls"][0]
    positions = args.positions or [2 * num_pairs - 1, L - 1]
    batches = make_lm_eval_sets(task, (L,), n_batches=args.batches,
                                batch=args.batch)[L]
    H = model.blocks[0].mixer.H
    acc = {}           # (block, pos) -> list of stat dicts
    spectra = {}
    for x, _ in batches:
        with ScanTap() as tap, torch.no_grad():
            model(x.to(device))
        for bi, c in enumerate(tap.calls):
            for t in positions:
                S = state_at(c, t)
                st, sv = spectrum_stats(S)
                acc.setdefault((bi, t), []).append({k: v.cpu() for k, v in st.items()})
                spectra.setdefault((bi, t), []).append(sv.cpu())
    res = {"run": run_name, "step": step, "ckpt": str(ckpt), "L": L,
           "positions": positions, "blocks": {}}
    print(f"== {run_name} step {step} L {L}  (state {model.blocks[0].mixer.P}x"
          f"{model.blocks[0].mixer.n} per head; positions {positions})")
    print(f"  {'block':>5} {'pos':>5} {'eff_rank':>9} {'stable':>7} {'num@1e-2':>9} "
          f"{'top1':>6} {'|S|_F':>7} | per-head eff_rank")
    for (bi, t), rows in sorted(acc.items()):
        cat = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}   # [B*H*nb]
        per_head = {k: cat[k].view(-1, H).mean(0) for k in cat}      # [H]
        mean = {k: cat[k].mean().item() for k in cat}
        sv = torch.cat(spectra[(bi, t)]).mean(0)
        res["blocks"][f"b{bi}_t{t}"] = {
            **mean, "per_head_eff_rank": per_head["eff_rank"].tolist(),
            "mean_spectrum": sv.tolist()}
        print(f"  {bi:>5} {t:>5} {mean['eff_rank']:9.2f} {mean['stable_rank']:7.2f} "
              f"{mean['num_rank']:9.1f} {mean['top1_share']:6.2f} {mean['fro_norm']:7.2f} | "
              + " ".join(f"{v:.1f}" for v in per_head["eff_rank"].tolist()))
    od = out / "state_rank"
    od.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"step{step}" if isinstance(step, int) else "final")
    (od / f"{run_name}.{tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
