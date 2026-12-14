"""Run MQAR or enwik8 for selected models, seeds and learning rates.

Run names include the task and training length. Use a new output directory
when changing the training schedule or initialization.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lm_tasks import LM_TASKS
from src.train_lm import lm_completed, run_lm_cell

# The pre-2026-08-27 block: no output gate, no short conv, uniform 0.95/step
# decay, erase/β ≈ 0.02, q scaled by n^-1/2. Compose investigation arms on
# top of this so their deltas stay what they were measured against.
LEGACY = {"out_gate": False, "short_conv": 0, "decay_timescales": None,
          "beta_init_bias": -4.0, "norm_q": False}

ARMS = [
    ("step2-gdn2", "gdn2", True, None),
    ("step2-mamba2", "mamba2", True, None),
    ("d1-gdn2", "gdn2", False, None),        # published-protocol block
    ("d1-gdn2-legacy", "gdn2", False, dict(LEGACY)),
    ("step2-gdn2-legacy", "gdn2", True, dict(LEGACY)),

    # Address overlap penalties conditioned on value similarity.
    ("d1-gdn2-alloc", "gdn2", False,
     {"alloc_mode": "pairwise", "alloc_weight": 1e-2, "alloc_chunk": 64}),
    ("d1-gdn2-alloc-mse", "gdn2", False,
     {"alloc_mode": "pairwise", "alloc_weight": 1e-2, "alloc_chunk": 64,
      "alloc_form": "mse"}),
    ("d1-gdn2-alloc-mse-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "pairwise", "alloc_weight": 1e-2,
      "alloc_chunk": 64, "alloc_form": "mse"}),
    ("d1-gdn2-alloc-mse-w0.1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "pairwise", "alloc_weight": 0.1,
      "alloc_chunk": 64, "alloc_form": "mse"}),
    ("d1-gdn2-alloc-mse-w1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "pairwise", "alloc_weight": 1.0,
      "alloc_chunk": 64, "alloc_form": "mse"}),

    # Read-side losses use the previous token as the key for MQAR.
    ("d1-gdn2-read", "gdn2", False,
     {"alloc_mode": "readside", "alloc_weight": 1e-2, "alloc_chunk": 64,
      "alloc_query_offset": 1}),
    ("d1-gdn2-read-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "readside", "alloc_weight": 1e-2,
      "alloc_chunk": 64, "alloc_query_offset": 1}),
    ("d1-gdn2-read-w0.1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "readside", "alloc_weight": 0.1,
      "alloc_chunk": 64, "alloc_query_offset": 0}),
    ("d1-gdn2-read-w1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "readside", "alloc_weight": 1.0,
      "alloc_chunk": 64, "alloc_query_offset": 0}),
    ("d1-gdn2-read-w0.1-off1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "readside", "alloc_weight": 0.1,
      "alloc_chunk": 64, "alloc_query_offset": 1}),
    ("d1-gdn2-read-w1-off1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "readside", "alloc_weight": 1.0,
      "alloc_chunk": 64, "alloc_query_offset": 1}),

    # Paired control and transported-read losses (src/effective.py).
    ("d1-gdn2-ctl-cloud", "gdn2", False, {"scan_impl": "cloud"}),
    ("d1-gdn2-reff-w0.1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 0.1,
      "alloc_chunk": 32, "alloc_tau": 0.1}),
    ("d1-gdn2-reff-w1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 1.0,
      "alloc_chunk": 32, "alloc_tau": 0.1}),
    ("d1-gdn2-reff-frac-w0.1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 0.1,
      "alloc_chunk": 32, "alloc_tau": 0.1, "alloc_eff_form": "fraction"}),
    ("d1-gdn2-reff-frac-w1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 1.0,
      "alloc_chunk": 32, "alloc_tau": 0.1, "alloc_eff_form": "fraction"}),
    ("d1-gdn2-reff-signed-w0.1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 0.1,
      "alloc_chunk": 32, "alloc_tau": 0.1, "alloc_eff_form": "signed"}),
    ("d1-gdn2-reff-signed-w1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 1.0,
      "alloc_chunk": 32, "alloc_tau": 0.1, "alloc_eff_form": "signed"}),
    ("d1-gdn2-reff-signed-w0.01-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 0.01,
      "alloc_chunk": 32, "alloc_tau": 0.1, "alloc_eff_form": "signed"}),
    ("d1-gdn2-reff-sfrac-w1-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "effective", "alloc_weight": 1.0,
      "alloc_chunk": 32, "alloc_tau": 0.1, "alloc_eff_form": "sfrac"}),
    ("d1-gdn2-ortho", "gdn2", False,
     {"alloc_mode": "pairwise", "alloc_weight": 1e-2, "alloc_chunk": 64,
      "alloc_target": "zero"}),
    ("d1-mamba2", "mamba2", False, None),

    # Widen the feed-forward or recurrent state, or freeze the area readout.
    ("d1-gdn2-wide", "gdn2", False, {"ffn_mult": 3}),
    ("d1-gdn2-fast", "gdn2", False,
     {**LEGACY, "beta_init_bias": 0.0, "decay_timescales": (2.0, 512.0)}),
    ("step2-gdn2-frozen", "gdn2", True,
     {"gate2_init": 0.0, "freeze_gate2": True}),
    ("d1-gdn2-h16", "gdn2", False, {"n_heads": 16}),

    # Value-pair states scale quadratically with head_dim.
    ("step2v-gdn2", "gdn2", True, {"deg2_mode": "sym2k",
                                   "scan_impl": "fused"}),
    ("overwrite-v2-gdn2-control", "gdn2", True,
     {"deg2_mode": "overwrite", "overwrite_q": "learned",
      "overwrite_b": "learned", "overwrite_weight": "ones",
      "scan_impl": "fused"}),
    ("overwrite-v2-gdn2", "gdn2", True,
     {"deg2_mode": "overwrite", "overwrite_q": "tied",
      "overwrite_b": "y1", "overwrite_weight": "beta_r",
      "scan_impl": "fused"}),
    ("overwrite-frame-gdn2-mq", "gdn2", True,
     {"deg2_mode": "overwrite_frame", "frame_r": "learned",
      "frame_b": "y1", "overwrite_weight": "beta_r",
      "scan_impl": "fused", "n_heads": 16, "head_dim": 8,
      "chunk": 128}),
    ("overwrite-v2-gdn2-mq", "gdn2", True,
     {"deg2_mode": "overwrite", "overwrite_q": "tied",
      "overwrite_b": "y1", "overwrite_weight": "beta_r",
      "scan_impl": "fused", "n_heads": 16, "head_dim": 16,
      "chunk": 128}),  # halves NC: chunk summaries are O(lanes*NC*P^2*n^2)
    ("overwrite-v2-gdn2-ones", "gdn2", True,
     {"deg2_mode": "overwrite", "overwrite_q": "tied",
      "overwrite_b": "y1", "overwrite_weight": "ones",
      "scan_impl": "fused"}),
    ("overwrite-frame-gdn2-cloud", "gdn2", True,
     {"deg2_mode": "overwrite_frame", "frame_r": "learned",
      "frame_b": "y1", "overwrite_weight": "beta_r",
      "scan_impl": "cloud", "n_heads": 16, "head_dim": 16,
      "chunk": 128}),
    ("overwrite-frame-gdn2-cloud-p32", "gdn2", True,
     {"deg2_mode": "overwrite_frame", "frame_r": "learned",
      "frame_b": "y1", "overwrite_weight": "beta_r",
      "scan_impl": "cloud", "n_heads": 8, "head_dim": 32,
      "chunk": 128}),  # baseline geometry (H8xP32)
    ("overwrite-v2-gdn2-cloud", "gdn2", True,
     {"deg2_mode": "overwrite", "overwrite_q": "tied",
      "overwrite_b": "y1", "overwrite_weight": "beta_r",
      "scan_impl": "cloud", "n_heads": 16, "head_dim": 16,
      "chunk": 128}),
    ("d1-gdn2-cloud", "gdn2", False, {"scan_impl": "cloud"}),

    # One-factor changes to the legacy block and their combinations.
    ("d1-gdn2-decay-cloud", "gdn2", False,
     {**LEGACY, "scan_impl": "cloud", "decay_timescales": (2, 512)}),
    ("d1-gdn2-decay", "gdn2", False, {**LEGACY, "decay_timescales": (2, 512)}),
    ("d1-gdn2-wg-cloud", "gdn2", False,
     {**LEGACY, "scan_impl": "cloud", "write_gate_init_bias": -4.0}),
    ("d1-gdn2-wg", "gdn2", False, {**LEGACY, "write_gate_init_bias": -4.0}),
    ("d1-gdn2-frz-cloud", "gdn2", False,
     {**LEGACY, "scan_impl": "cloud", "freeze_transition_steps": 5000}),
    ("d1-gdn2-frzdecay-cloud", "gdn2", False,
     {**LEGACY, "scan_impl": "cloud", "freeze_transition_steps": 5000,
      "decay_timescales": (2, 512)}),
    ("d1-gdn2-frz", "gdn2", False, {**LEGACY, "freeze_transition_steps": 5000}),
    ("d1-gdn2-conv-cloud", "gdn2", False,
     {**LEGACY, "scan_impl": "cloud", "short_conv": 2}),
    ("d1-gdn2-conv", "gdn2", False, {**LEGACY, "short_conv": 2}),
    ("d1-gdn2-all-cloud", "gdn2", False,
     {**LEGACY, "scan_impl": "cloud", "decay_timescales": (2, 512),
      "freeze_transition_steps": 5000, "short_conv": 2}),
    ("d1-gdn2-all", "gdn2", False,
     {**LEGACY, "decay_timescales": (2, 512), "freeze_transition_steps": 5000,
      "short_conv": 2}),
    ("d1-gdn2-alloc-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "pairwise", "alloc_weight": 1e-2,
      "alloc_chunk": 64}),
    ("d1-gdn2-ortho-cloud", "gdn2", False,
     {"scan_impl": "cloud", "alloc_mode": "pairwise", "alloc_weight": 1e-2,
      "alloc_chunk": 64, "alloc_target": "zero"}),

    # Warm starts require local checkpoints from a 32-pair run.
    ("step2-gdn2-ft32", "gdn2", True,
     {**LEGACY, "init_from":
      "results_ladder/ckpt/step2-gdn2_s0_lr0.001_mqar32_L512.final.pt"}),
    ("d1-gdn2-ft32", "gdn2", False,
     {**LEGACY, "init_from":
      "results_ladder/ckpt/d1-gdn2_s0_lr0.001_mqar32_L512.final.pt"}),
    ("attn", "attention", False, None),
]

# Test 1 compensates for the value gate by reducing the hidden width
# of the feed-forward layer from 2d to 3d/2. See DECISION_RULES.md §4.6.
T1_X10 = {"d_model": 512, "n_heads": 16, "head_dim": 32, "key_dim": 16,
          "gen_width": 256, "n_blocks": 11}
T1_MECH = {"a0": {}, "a1": {"centred_write": True},
           "a2": {"value_decay": True},
           "a3": {"centred_write": True, "value_decay": True}}


def _test1_arms():
    arms = []
    for scale, dims in (("", {}), ("-x10", T1_X10)):
        d = dims.get("d_model", 256)
        for tag, mech in T1_MECH.items():
            ov = {**dims, **mech}
            if mech:
                ov["ffn_hidden"] = 3 * d // 2
            for prof, impl in (("", {}), ("-cloud", {"scan_impl": "cloud"})):
                arms.append((f"t1-{tag}{scale}{prof}", "gdn2", False,
                             {**ov, **impl} or None))
    return arms


ARMS += _test1_arms()

TASK_DEFAULTS = {
    "mqar": dict(train_L=256, eval_Ls=(256, 512, 1024)),
    "enwik8": dict(train_L=512, eval_Ls=(512, 1024, 2048)),
    # capacity-ladder rungs: retention stress at 4x and 8x the train length
    **{f"mqar{p}": dict(train_L=512, eval_Ls=(512, 2048, 4096))
       for p in (16, 32, 64, 96)},
    # middle-regime probe: pilot geometry, pairs near per-head key capacity
    **{f"mqar{p}p": dict(train_L=256, eval_Ls=(256, 512, 1024))
       for p in (12, 14, 16)},
    # ladder v2: constant 16 queries/sequence at every rung
    **{f"mqar{p}v2": dict(train_L=512, eval_Ls=(512, 2048, 4096))
       for p in (16, 24, 32, 48, 64, 96)},
    # curriculum: train on 8..96 pairs, eval pinned at 96
    "mqar96c": dict(train_L=512, eval_Ls=(512, 2048, 4096)),
    # big-vocab rungs past the 16-dim address floor (lm_tasks.BIG_KEYS)
    **{f"mqar{p}b": dict(train_L=1024, eval_Ls=(1024, 2048, 4096))
       for p in (192, 256, 320)},
    "mqar256bc": dict(train_L=1024, eval_Ls=(1024, 2048, 4096)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(LM_TASKS), required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--arms", nargs="+",
                    choices=[a[0] for a in ARMS],
                    default=["step2-gdn2", "step2-mamba2", "d1-gdn2", "d1-mamba2", "attn"])
    ap.add_argument("--train-l", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if os.environ.get("STEP2_REQUIRE_CUDA") == "1" and args.device != "cuda":
        raise SystemExit("STEP2_REQUIRE_CUDA=1 but CUDA is unavailable")
    defaults = TASK_DEFAULTS[args.task]
    train_L = args.train_l or defaults["train_L"]
    eval_Ls = defaults["eval_Ls"]
    out = Path(args.out or f"results_{args.task}")
    device = torch.device(args.device)

    done = lm_completed(out / "results.csv")
    arms = [a for a in ARMS if a[0] in args.arms]
    for arm, family, deg2, overrides in arms:
        for lr in args.lrs:
            for seed in args.seeds:
                key = (arm, seed, lr, args.steps, args.task, train_L)
                if key in done:
                    print(f"skip (done): {key}")
                    continue
                rec = (out / "final"
                       / f"{arm}_s{seed}_lr{lr:g}_{args.task}_L{train_L}.json")
                if rec.exists() and '"diverged_at"' in rec.read_text():
                    print(f"skip (diverged earlier): {key}")
                    continue
                print(f"== {arm} {args.task} lr={lr:g} seed={seed}")
                try:
                    run_lm_cell(arm, family, deg2, seed, lr, args.steps, out,
                                device, task_name=args.task, train_L=train_L,
                                eval_Ls=eval_Ls, batch=args.batch,
                                log_every=args.log_every,
                                cfg_overrides=overrides)
                except FloatingPointError as e:
                    # recorded in final/<run>.json; the grid carries on
                    print(f"DIVERGED: {e}", flush=True)


if __name__ == "__main__":
    main()
