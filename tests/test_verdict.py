"""The committed decision-rule arithmetic (DECISION_RULES.md section 4)."""
import math

from src.verdict import (
    beats,
    best_lr,
    evaluate_test1,
    margin,
    sample_std,
    seed_std,
    within_or_better,
)


def test_seed_std_is_pooled_sample_std():
    xs, ys = [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]
    assert sample_std(xs) == 1.0 and sample_std(ys) == 0.0
    assert abs(seed_std(xs, ys) - math.sqrt(0.5)) < 1e-12


def test_beats_needs_both_the_margin_and_two_std():
    a0 = [1.600, 1.602, 1.598]                       # std 0.002
    assert beats([1.570, 1.572, 1.568], a0, 2.0, True, min_margin=0.02)
    # 0.015 bpb better with tiny noise: fails the 0.02 floor
    assert not beats([1.585, 1.587, 1.583], a0, 2.0, True, min_margin=0.02)
    # 0.03 bpb better but noisy (std 0.03 -> pooled 0.0213): fails 2 std
    assert not beats([1.54, 1.57, 1.60], a0, 2.0, True, min_margin=0.02)
    # higher-is-better metrics flip the sign
    assert beats([0.9, 0.91, 0.89], [0.5, 0.51, 0.49], 2.0, False)
    assert margin([0.9], [0.5], False) > 0 > margin([0.9], [0.5], True)


def test_within_one_std_or_better():
    c2 = [0.80, 0.82, 0.78]                           # std 0.02
    assert within_or_better([0.79, 0.81, 0.77], c2, 1.0, False)   # -0.01
    assert within_or_better([0.90, 0.92, 0.88], c2, 1.0, False)   # better
    assert not within_or_better([0.70, 0.72, 0.68], c2, 1.0, False)


def _runs(arm, lr, vals, tests=None, **extra):
    tests = tests or vals
    return [dict(arm=arm, lr=lr, seed=s, val_bpb_full_512=v,
                 test_bpb_full_512=t, **extra)
            for s, (v, t) in enumerate(zip(vals, tests))]


def test_best_lr_skips_diverged_and_incomplete():
    runs = (_runs("a0", 1e-3, [1.60, 1.61, 1.59])
            + _runs("a0", 3e-4, [1.65, 1.66, 1.64])
            + _runs("a0", 3e-3, [1.50, 1.50])                 # 2 seeds only
            + [dict(arm="a0", lr=1e-2, seed=s, diverged_at=40)
               for s in range(3)])
    lr, rs = best_lr(runs, "val_bpb_full_512", True)
    assert lr == 1e-3 and [r["seed"] for r in rs] == [0, 1, 2]
    assert best_lr(runs[-3:], "val_bpb_full_512", True) == (None, [])


def test_test1_selects_on_val_and_judges_on_test():
    runs = (_runs("a0", 1e-3, [1.60, 1.60, 1.60], [1.580, 1.582, 1.578])
            # a1: best on val, clears the bar on test
            + _runs("a1", 1e-3, [1.55, 1.55, 1.55], [1.550, 1.552, 1.548])
            # a2: better on TEST than a1 but worse on val -> not selected
            + _runs("a2", 1e-3, [1.56, 1.56, 1.56], [1.50, 1.50, 1.50])
            + _runs("a3", 1e-3, [1.61, 1.61, 1.61], [1.59, 1.59, 1.59]))
    out = evaluate_test1(runs, 512)
    assert out["best"] == "a1" and out["passes"]
    assert abs(out["margin_bpb"] - 0.03) < 1e-9

    worse = [r for r in runs if r["arm"] in ("a0", "a3")]
    out = evaluate_test1(worse, 512)
    assert out["best"] == "a3" and not out["passes"]
