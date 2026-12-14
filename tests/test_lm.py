"""LM-tier tasks: generators, recoverability, and learnability smoke."""
import pytest
import torch

from src.block import Backbone, param_groups
from src.config import Step2Config
from src.lm_tasks import (
    ENWIK8_PATH,
    IGNORE,
    LM_TASKS,
    MQAR_KEYS,
    MQAR_VALS,
    make_enwik8_batch,
    make_mqar_batch,
    mqar_metric,
)


def test_mqar_generator_contract():
    gen = torch.Generator().manual_seed(0)
    x, t = make_mqar_batch(gen, B=8, L=128, num_pairs=8)
    assert x.shape == (8, 128) and t.shape == (8, 128)
    assert (t != IGNORE).sum(dim=1).eq(8).all()          # one query per pair
    for b in range(8):
        pairs = {x[b, 2 * i].item(): x[b, 2 * i + 1].item() for i in range(8)}
        assert len(pairs) == 8                            # distinct keys
        for pos in (t[b] != IGNORE).nonzero().flatten():
            key = x[b, pos].item()
            assert key in pairs and t[b, pos].item() == pairs[key]
    # deterministic under the seed
    gen2 = torch.Generator().manual_seed(0)
    x2, t2 = make_mqar_batch(gen2, B=8, L=128, num_pairs=8)
    assert torch.equal(x, x2) and torch.equal(t, t2)
    # values live in the value vocab range
    vals = t[t != IGNORE]
    assert (vals >= MQAR_KEYS).all() and (vals < MQAR_KEYS + MQAR_VALS).all()


def test_mqar_ladder_contract():
    """Hardest rung (96 pairs): distinct keys, recoverable bindings, 8x eval L."""
    task = LM_TASKS["mqar96"]
    assert task.vocab == 320
    gen = torch.Generator().manual_seed(5)
    for L in (512, 4096):
        x, t = task.make_batch(gen, 4, L)
        assert (t != IGNORE).sum(dim=1).eq(96).all()
        for b in range(4):
            pairs = {x[b, 2 * i].item(): x[b, 2 * i + 1].item()
                     for i in range(96)}
            assert len(pairs) == 96
            for pos in (t[b] != IGNORE).nonzero().flatten():
                assert t[b, pos].item() == pairs[x[b, pos].item()]


@pytest.mark.skipif(not ENWIK8_PATH.exists(), reason="enwik8 data missing")
def test_enwik8_generator_contract():
    gen = torch.Generator().manual_seed(1)
    x, t = make_enwik8_batch(gen, B=4, L=256)
    assert x.shape == (4, 256) and t.shape == (4, 256)
    assert torch.equal(x[:, 1:], t[:, :-1])               # shifted by one
    assert x.max() < 256 and x.min() >= 0


@pytest.mark.parametrize("family,use_degree2",
                         [("gdn2", True), ("attention", False)])
def test_lm_model_forward_backward(family, use_degree2):
    task = LM_TASKS["mqar"]
    cfg = Step2Config(d_model=64, n_blocks=2, n_heads=2, head_dim=32,
                      key_dim=16, gen_width=32, family=family,
                      use_degree2=use_degree2, vocab=task.vocab,
                      input_dim=None, out_dim=task.vocab, chunk=32,
                      use_checkpoint=False)
    model = Backbone(cfg)
    gen = torch.Generator().manual_seed(2)
    x, t = task.make_batch(gen, 4, 64)
    loss = task.loss(model(x), t)
    loss.backward()
    assert torch.isfinite(loss)
    assert 0.0 <= mqar_metric(model(x), t) <= 1.0


def test_mqar_fixed_batch_overfit_attention():
    """Attention memorizes a fixed small MQAR batch — end-to-end learnability."""
    torch.manual_seed(3)
    task = LM_TASKS["mqar"]
    cfg = Step2Config(d_model=64, n_blocks=2, n_heads=2, head_dim=32,
                      key_dim=16, gen_width=32, family="attention",
                      use_degree2=False, vocab=task.vocab, input_dim=None,
                      out_dim=task.vocab, use_checkpoint=False)
    model = Backbone(cfg)
    gen = torch.Generator().manual_seed(4)
    x, t = task.make_batch(gen, 16, 64, num_pairs=4)
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=3e-3,
                            betas=(0.9, 0.95))
    for _ in range(150):
        loss = task.loss(model(x), t)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    assert mqar_metric(model(x), t) > 0.9

def test_freeze_transition_steps_pins_head_lr():
    from src.block import Backbone
    from src.config import Step2Config
    from src.train_lm import LM_DIMS, build_optimizer
    cfg = Step2Config(**dict(LM_DIMS, family="gdn2", use_degree2=False, vocab=32,
                             input_dim=None, out_dim=32, n_blocks=2,
                             freeze_transition_steps=3))
    model = Backbone(cfg)
    opt, sched = build_optimizer(model, cfg, 1e-3, 100)
    head_ids = {id(p) for blk in model.blocks for p in blk.mixer.transition.head.parameters()}
    frozen_groups = [g for g in opt.param_groups if any(id(p) in head_ids for p in g["params"])]
    other_groups = [g for g in opt.param_groups if not any(id(p) in head_ids for p in g["params"])]
    assert frozen_groups and other_groups
    assert all(all(id(p) in head_ids for p in g["params"]) for g in frozen_groups)
    n_all = sum(1 for _ in model.parameters())
    assert sum(len(g["params"]) for g in opt.param_groups) == n_all
    for step in range(5):
        lrs = {id(g): g["lr"] for g in opt.param_groups}
        for g in frozen_groups:
            assert (lrs[id(g)] == 0.0) == (step < 3), (step, lrs[id(g)])
        for g in other_groups:
            assert lrs[id(g)] > 0.0
        opt.step()
        sched.step()
    # no-freeze default keeps the plain two-group layout
    cfg0 = Step2Config(**dict(LM_DIMS, family="gdn2", use_degree2=False, vocab=32,
                              input_dim=None, out_dim=32, n_blocks=2))
    opt0, _ = build_optimizer(Backbone(cfg0), cfg0, 1e-3, 100)
    assert len(opt0.param_groups) == 2


def test_aux_loss_enabled_for_every_alloc_mode():
    from src.config import Step2Config
    from src.train import aux_loss_enabled
    base = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                chunk=16, use_degree2=False, family="gdn2")
    assert not aux_loss_enabled(Step2Config(**base))
    assert not aux_loss_enabled(Step2Config(**base, alloc_mode="pairwise", alloc_weight=0.0))
    assert aux_loss_enabled(Step2Config(**base, alloc_mode="pairwise", alloc_weight=1e-2))
    assert aux_loss_enabled(Step2Config(**base, alloc_mode="readside", alloc_weight=1e-2))


def test_enwik8_uses_disjoint_splits(tmp_path, monkeypatch):
    from src import lm_tasks

    path = tmp_path / "enwik8"
    with path.open("wb") as stream:
        stream.seek(89_999_999)
        stream.write(b"ab")
        stream.truncate(100_000_000)
    monkeypatch.setattr(lm_tasks, "ENWIK8_PATH", path)
    monkeypatch.setattr(lm_tasks, "_ENWIK8", None)
    splits = lm_tasks._enwik8()
    assert len(splits["train"]) == 90_000_000
    assert len(splits["val"]) == 5_000_000
    assert splits["train"][-1] == ord("a")
    assert splits["val"][0] == ord("b")
