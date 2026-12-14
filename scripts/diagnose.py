"""Compare signed-area supervision, input scaling and attention width.

The canary supplies the running area as an extra input to check the loss
and evaluation pipeline.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block import Backbone, param_groups
from src.config import Step2Config
from src.train import lr_lambda, set_protocol


def make_batch(gen, B, L, *, per_position=False, unit_scale=False,
               answer_channel=False, device="cpu"):
    x = torch.randn(B, L, 2, generator=gen) * L ** -0.5
    c = x.cumsum(1)
    cprev = c - x
    cross = cprev[..., 0] * x[..., 1] - cprev[..., 1] * x[..., 0]
    a_run = 0.5 * cross.cumsum(1)                    # running signed area [B, L]
    target = a_run if per_position else a_run[:, -1:]
    inp = x * L ** 0.5 if unit_scale else x
    if answer_channel:
        inp = torch.cat([inp, a_run.unsqueeze(-1)], dim=-1)
    return inp.to(device), target.to(device)


def run(name, family, use_degree2, *, input_dim=2, per_position=False,
        unit_scale=False, answer_channel=False, steps=4000, L=128, B=32,
        lr=1e-3, d_model=128, n_blocks=2, n_heads=4, head_dim=32,
        device="cuda", log_every=500, seed=0, eval_Ls=None):
    torch.manual_seed(seed)
    cfg = Step2Config(family=family, use_degree2=use_degree2,
                      input_dim=input_dim, out_dim=1, d_model=d_model,
                      n_blocks=n_blocks, n_heads=n_heads, head_dim=head_dim,
                      chunk=min(64, L))
    model = Backbone(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, steps))
    kw = dict(per_position=per_position, unit_scale=unit_scale,
              answer_channel=answer_channel)
    train_gen = torch.Generator().manual_seed(1234 + seed)
    eval_Ls = tuple(eval_Ls or (L,))
    evals = {eL: make_batch(torch.Generator().manual_seed(987654 + eL), 256, eL,
                            device="cpu", **kw) for eL in eval_Ls}

    @torch.no_grad()
    def eval_r2f():
        model.eval()
        out = {}
        for eL, (ex, et) in evals.items():
            preds = []
            for i in range(0, ex.shape[0], 64):
                preds.append(model(ex[i:i + 64].to(device)).squeeze(-1)[:, -1].cpu())
            pf = torch.cat(preds)
            tf = et[:, -1]
            out[eL] = (1 - (pf - tf).square().mean()
                       / (tf - tf.mean()).square().mean()).item()
        model.train()
        return out

    params = sum(p.numel() for p in model.parameters())
    print(f"== {name}: {family} deg2={use_degree2} pp={per_position} "
          f"unit={unit_scale} canary={answer_channel} L={L} steps={steps} "
          f"lr={lr:g} d={d_model}x{n_blocks} params={params:,}", flush=True)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        x, tgt = make_batch(train_gen, B, L, device=device, **kw)
        pred = model(x).squeeze(-1)
        loss = ((pred - tgt).square().mean() if per_position
                else (pred[:, -1:] - tgt).square().mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            r2 = eval_r2f()
            msg = f"  {name} step {step:5d} loss {loss.item():.5f} " + \
                " ".join(f"r2@{eL}={v:+.4f}" for eL, v in r2.items())
            print(msg, flush=True)
    print(f"  {name} done in {(time.perf_counter() - t0) / 60:.1f} min\n", flush=True)


VARIANTS = {
    "canary": dict(family="attention", use_degree2=False, input_dim=3,
                   answer_channel=True, steps=1500),
    "pp-attn": dict(family="attention", use_degree2=False, per_position=True),
    "pp-d1-mamba2": dict(family="mamba2", use_degree2=False, per_position=True),
    "pp-step2": dict(family="gdn2", use_degree2=True, per_position=True,
                     steps=3000),
    "unit-attn": dict(family="attention", use_degree2=False, unit_scale=True),
    "big-attn": dict(family="attention", use_degree2=False, d_model=256,
                     n_blocks=4, head_dim=64, steps=6000),
    # fairness / claim follow-ups
    "pp-step2-gen": dict(family="gdn2", use_degree2=True, per_position=True,
                         steps=3000, eval_Ls=(128, 256, 512, 1024)),
    "pp-attn-20k": dict(family="attention", use_degree2=False,
                        per_position=True, steps=20000, log_every=2000),
    "pp-d1-mamba2-20k": dict(family="mamba2", use_degree2=False,
                             per_position=True, steps=20000, log_every=2000),
    "pp-d1-gdn2-20k": dict(family="gdn2", use_degree2=False,
                           per_position=True, steps=20000, log_every=2000),
    "pp-d1-gdn2-gen": dict(family="gdn2", use_degree2=False,
                           per_position=True, steps=20000, log_every=2000,
                           eval_Ls=(128, 256, 512, 1024)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--only", nargs="+", choices=list(VARIANTS))
    args = ap.parse_args()
    set_protocol(args.device)
    for name in (args.only or VARIANTS):
        run(name, device=args.device, **VARIANTS[name])


if __name__ == "__main__":
    main()
