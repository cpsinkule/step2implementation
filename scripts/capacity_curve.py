"""Zero-shot capacity curve: evaluate a trained MQAR checkpoint at other loads.

    python scripts/capacity_curve.py --arm d1-gdn2-cloud --task mqar96 --out results_pub
    python scripts/capacity_curve.py --arm d1-gdn2-alloc-mse-cloud --task mqar96 \
        --loads 32 64 96 112 128 --L 512 2048

Capacity is the load at which accuracy falls, not accuracy at one rung.
Builds ladder-vocab batches (128 keys / 128 values / 64 noise, every pair
queried) at each requested pair count and reports exact-match accuracy at
each eval length, plus the same-sequence-collision share of the errors.
Same eval seeds for every checkpoint, so curves are comparable.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_mqar_errors import build_model, task_layout
from scripts.run_lm import TASK_DEFAULTS
from src.lm_tasks import IGNORE, LADDER_NOISE, LM_TASKS, make_mqar_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--task", required=True, help="task the checkpoint was trained on")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default="results_pub")
    ap.add_argument("--loads", nargs="+", type=int, default=[32, 48, 64, 80, 96, 112, 128])
    ap.add_argument("--L", nargs="+", type=int, default=[512, 2048])
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    task = LM_TASKS[args.task]
    train_L = TASK_DEFAULTS[args.task]["train_L"]
    run = f"{args.arm}_s{args.seed}_lr{args.lr:g}_{args.task}_L{train_L}"
    ckpt = Path(args.ckpt) if args.ckpt else Path(args.out) / "ckpt" / f"{run}.final.pt"
    device = torch.device(args.device)
    model, _ = build_model(args.arm, task, device)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.eval()
    _, n_keys, n_vals = task_layout(args.task, task)

    table = {}
    for L in args.L:
        for p in args.loads:
            if L < 2 * p + p:
                continue
            gen = torch.Generator().manual_seed(424242 + L * 1000 + p)
            correct = total = coll = errs = 0
            with torch.no_grad():
                for _ in range(args.batches):
                    x, t = make_mqar_batch(gen, args.batch, L, device, num_pairs=p,
                                           n_keys=n_keys, n_vals=n_vals,
                                           n_noise=LADDER_NOISE)
                    pred = model(x).argmax(-1)
                    m = t != IGNORE
                    hit = (pred == t) & m
                    correct += int(hit.sum())
                    total += int(m.sum())
                    vals = x[:, 1:2 * p + 1:2]
                    wrong = m & ~hit
                    for b in range(x.shape[0]):
                        stored = set(vals[b].tolist())
                        for j in wrong[b].nonzero().flatten().tolist():
                            errs += 1
                            coll += int(int(pred[b, j]) in stored)
            table[(L, p)] = {"acc": correct / max(total, 1),
                             "collision_share": coll / max(errs, 1)}
    (Path(args.out) / "capacity").mkdir(parents=True, exist_ok=True)
    jp = Path(args.out) / "capacity" / f"{run}.json"
    jp.write_text(json.dumps({"run": run, "ckpt": str(ckpt),
                              "table": {f"L{L}_p{p}": v for (L, p), v in table.items()}},
                             indent=2))
    print(f"{run}")
    print("  L     " + "".join(f"p={p:<7d}" for p in args.loads))
    for L in args.L:
        row = "".join(f"{table[(L, p)]['acc']:<9.3f}" if (L, p) in table else "   -     "
                      for p in args.loads)
        print(f"  {L:<5d} {row}")
    print(f"  wrote {jp}")


if __name__ == "__main__":
    main()
