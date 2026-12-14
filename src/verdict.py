"""Statistics behind DECISION_RULES.md -- kept in one place so every test
applies the committed definitions the same way.

A "run" is a dict with at least: arm, lr, seed, and the metric keys used.
A run that diverged (non-finite loss) carries "diverged_at".
"""
import math
from collections import defaultdict


def mean(xs):
    return sum(xs) / len(xs)


def sample_std(xs):
    """n - 1 denominator (rule 4.1)."""
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def seed_std(xs, ys):
    """Rule 4.1: s = sqrt((s_X^2 + s_Y^2) / 2)."""
    return math.sqrt((sample_std(xs) ** 2 + sample_std(ys) ** 2) / 2.0)


def margin(xs, ys, lower_better):
    """Difference of means, positive when X is better than Y."""
    return (mean(ys) - mean(xs)) if lower_better else (mean(xs) - mean(ys))


def beats(xs, ys, k, lower_better, min_margin=0.0):
    """X beats Y by more than k seed standard deviations (and by at least
    min_margin in the metric's units)."""
    d = margin(xs, ys, lower_better)
    return d > k * seed_std(xs, ys) and d >= min_margin


def within_or_better(xs, ys, k, lower_better):
    """X is within k seed standard deviations of Y, or better."""
    return margin(xs, ys, lower_better) >= -k * seed_std(xs, ys)


def best_lr(runs, select_key, lower_better, n_seeds=3):
    """Rule 4.2. runs: one arm's runs on one task. Returns (lr, runs at that
    lr sorted by seed), or (None, []) when no lr is eligible. An lr is
    eligible when all n_seeds seeds finished with a finite loss."""
    by_lr = defaultdict(list)
    for r in runs:
        by_lr[r["lr"]].append(r)
    scored = []
    for lr, rs in by_lr.items():
        if any("diverged_at" in r for r in rs):
            continue
        seeds = {r["seed"] for r in rs}
        if len(seeds) < n_seeds or len(rs) != len(seeds):
            continue
        vals = [r[select_key] for r in rs]
        if not all(math.isfinite(v) for v in vals):
            continue
        scored.append((mean(vals), lr, sorted(rs, key=lambda r: r["seed"])))
    if not scored:
        return None, []
    scored.sort(key=lambda t: (t[0] if lower_better else -t[0], t[1]))
    return scored[0][1], scored[0][2]


def evaluate_test1(runs, L, arm_of=lambda r: r["arm"]):
    """Test 1 at one model scale. runs: enwik8 final records for arms
    a0..a3 (arm_of maps a record to 'a0'..'a3'). Returns a dict with each
    arm's best lr and per-seed metrics, the best of a1-a3 (by validation),
    and whether it clears the committed bar on the test split."""
    val, test = f"val_bpb_full_{L}", f"test_bpb_full_{L}"
    arms = {}
    for tag in ("a0", "a1", "a2", "a3"):
        lr, rs = best_lr([r for r in runs if arm_of(r) == tag], val, True)
        arms[tag] = {"lr": lr, "runs": rs,
                     "val": [r[val] for r in rs],
                     "test": [r[test] for r in rs]}
    out = {"arms": arms, "best": None, "passes": False}
    if arms["a0"]["lr"] is None:
        out["note"] = "A0 has no eligible lr"
        return out
    cands = [t for t in ("a1", "a2", "a3") if arms[t]["lr"] is not None]
    if not cands:
        out["note"] = "no eligible A1-A3 arm"
        return out
    best = min(cands, key=lambda t: mean(arms[t]["val"]))
    x, y = arms[best]["test"], arms["a0"]["test"]
    out.update(best=best, margin_bpb=margin(x, y, True),
               seed_std=seed_std(x, y),
               passes=beats(x, y, 2.0, True, min_margin=0.02))
    return out
