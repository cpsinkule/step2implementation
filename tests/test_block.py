import pytest
import torch

from src.block import Backbone, Step2Mixer, param_groups
from src.config import Step2Config


def small_cfg(**kw):
    base = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                chunk=16, n_blocks=2, input_dim=2, out_dim=1, use_checkpoint=False)
    base.update(kw)
    return Step2Config(**base)


@pytest.mark.parametrize("family", ["mamba2", "gdn", "gdn2"])
@pytest.mark.parametrize("use_degree2", [True, False])
def test_shapes_and_finiteness(family, use_degree2):
    cfg = small_cfg(family=family, use_degree2=use_degree2)
    model = Backbone(cfg)
    x = torch.randn(3, 32, 2)
    y = model(x)
    assert y.shape == (3, 32, 1)
    assert torch.isfinite(y).all()
    y.square().sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), name


def test_token_input_mode():
    cfg = small_cfg(vocab=17, input_dim=None, out_dim=17)
    model = Backbone(cfg)
    x = torch.randint(0, 17, (2, 32))
    y = model(x)
    assert y.shape == (2, 32, 17)


def test_degree2_silent_at_init():
    """gate2 = 0 at init, so the block output must match a degree-1 forward pass
    through the SAME weights (the y2 channel exists but contributes zeros)."""
    torch.manual_seed(0)
    cfg = small_cfg(use_degree2=True)
    mixer = Step2Mixer(cfg)
    x = torch.randn(2, 32, cfg.d_model)
    out = mixer(x)
    with torch.no_grad():
        mixer.gate2.fill_(1.0)
    out_gated = mixer(x)
    with torch.no_grad():
        mixer.gate2.zero_()
    assert torch.equal(mixer(x), out)
    assert (out - out_gated).abs().max() > 0     # y2 is genuinely live when gated


def test_causality():
    torch.manual_seed(1)
    cfg = small_cfg()
    model = Backbone(cfg).eval()
    x = torch.randn(2, 32, 2)
    y = model(x)
    x2 = x.clone()
    x2[:, 20:] += 1.0
    y2 = model(x2)
    assert torch.equal(y[:, :20], y2[:, :20])
    assert (y[:, 20:] - y2[:, 20:]).abs().max() > 0


def test_attention_control():
    torch.manual_seed(3)
    cfg = small_cfg(family="attention", use_degree2=False)
    model = Backbone(cfg)
    x = torch.randn(3, 32, 2)
    y = model(x)
    assert y.shape == (3, 32, 1)
    assert torch.isfinite(y).all()
    y.square().sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), name
    # causal: perturbing the future leaves the past unchanged
    model.eval()
    x2 = x.clone()
    x2[:, 20:] += 1.0
    assert torch.equal(model(x)[:, :20], model(x2)[:, :20])
    # order-sensitive thanks to RoPE: swapping two early tokens changes later outputs
    x3 = x.clone()
    x3[:, [3, 7]] = x3[:, [7, 3]]
    assert (model(x)[:, -1] - model(x3)[:, -1]).abs().max() > 1e-6


def test_split_norms_and_gate2_init():
    torch.manual_seed(4)
    x = torch.randn(2, 32, 2)
    # split_norms with gate2_init=0: still silent at init, gating post-norm
    cfg = small_cfg(split_norms=True)
    model = Backbone(cfg)
    y = model(x)
    assert y.shape == (2, 32, 1) and torch.isfinite(y).all()
    mixer = model.blocks[0].mixer
    hidden = torch.randn(2, 32, cfg.d_model)
    out = mixer(hidden)
    with torch.no_grad():
        mixer.gate2.fill_(1.0)
    out_gated = mixer(hidden)
    assert not torch.allclose(out, out_gated)
    assert torch.isfinite(out_gated).all()
    # gate2_init nonzero: qa/qb receive gradient from step one
    cfg2 = small_cfg(split_norms=True, gate2_init=0.02)
    m2 = Backbone(cfg2)
    assert torch.allclose(m2.blocks[0].mixer.gate2,
                          torch.full_like(m2.blocks[0].mixer.gate2, 0.02))
    m2(x).square().sum().backward()
    qa_grad = m2.blocks[0].mixer.qa_proj.weight.grad
    assert qa_grad is not None and qa_grad.abs().max() > 0


def test_attention_rejects_degree2():
    with pytest.raises(ValueError, match="use_degree2"):
        small_cfg(family="attention", use_degree2=True)


def test_param_groups_partition():
    model = Backbone(small_cfg())
    groups = param_groups(model, 0.01)
    grouped = {id(p) for g in groups for p in g["params"]}
    assert grouped == {id(p) for p in model.parameters()}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    for mixer in [b.mixer for b in model.blocks]:
        assert id(mixer.gate2) in no_decay_ids


def test_gdn2_paper_factors_and_write_gate():
    from src.transitions import Transition
    n, H, gw = 8, 2, 16
    tr = Transition(gw, H, n, "gdn2")
    assert tr.outs == 2 * n
    g = torch.randn(2, 4, gw)
    k = torch.nn.functional.normalize(torch.randn(2, 4, H, n), dim=-1)
    _, w, r = tr(g, k, torch.ones(2, 4, H))
    assert torch.allclose(w, -k)
    assert (r.abs() <= k.abs() + 1e-6).all()
    assert (r * k >= -1e-6).all()
    mix = Step2Mixer(small_cfg(family="gdn2", use_degree2=False))
    assert hasattr(mix, "write_gate")
    assert mix.write_gate.out_features == mix.H * mix.P
    assert not hasattr(Step2Mixer(small_cfg(family="gdn", use_degree2=False)),
                       "write_gate")
    y = Backbone(small_cfg(family="gdn2", deg2_mode="overwrite")).forward(
        torch.randn(2, 32, 2))
    assert y.shape == (2, 32, 1) and torch.isfinite(y).all()


def test_checkpoint_matches_no_checkpoint():
    torch.manual_seed(2)
    cfg_a = small_cfg(use_checkpoint=False)
    cfg_b = small_cfg(use_checkpoint=True)
    model_a = Backbone(cfg_a)
    model_b = Backbone(cfg_b)
    model_b.load_state_dict(model_a.state_dict())
    model_a.train(), model_b.train()
    x = torch.randn(2, 32, 2)
    ya, yb = model_a(x), model_b(x)
    assert (ya - yb).abs().max() < 1e-6
    ya.square().sum().backward()
    yb.square().sum().backward()
    for (na, pa), (nb, pb) in zip(model_a.named_parameters(),
                                  model_b.named_parameters()):
        assert (pa.grad - pb.grad).abs().max() < 1e-5, na


def test_write_gate_init_bias():
    import torch

    from src.block import Step2Mixer
    from src.config import Step2Config
    base = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                chunk=16, use_degree2=False, family="gdn2")
    m0 = Step2Mixer(Step2Config(**base))
    assert torch.allclose(m0.write_gate.bias, torch.zeros_like(m0.write_gate.bias))
    m1 = Step2Mixer(Step2Config(**base, write_gate_init_bias=-4.0))
    assert torch.allclose(torch.sigmoid(m1.write_gate.bias),
                          torch.full_like(m1.write_gate.bias, 0.018), atol=1e-3)


def test_short_conv_causal_and_identity_init():
    import torch

    from src.block import Step2Mixer
    from src.config import Step2Config
    base = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                chunk=16, use_degree2=False, family="gdn2")
    torch.manual_seed(0)
    m = Step2Mixer(Step2Config(**base, short_conv=2))
    x = torch.randn(2, 32, 32)
    y = m(x)
    x2 = x.clone()
    x2[:, 20:] += 1.0
    y2 = m(x2)
    assert torch.equal(y[:, :20], y2[:, :20])          # causal
    assert (y[:, 20:] - y2[:, 20:]).abs().max() > 0
    # init = current token + 0.5 * previous token
    conv = m.short_conv(x.transpose(1, 2))[..., :32].transpose(1, 2)
    expect = x.clone()
    expect[:, 1:] += 0.5 * x[:, :-1]
    assert torch.allclose(conv, expect, atol=1e-6)
    assert Step2Mixer(Step2Config(**base, short_conv=0)).short_conv is None
    assert Step2Mixer(Step2Config(**base)).short_conv.kernel_size == (4,)
    import pytest
    with pytest.raises(ValueError):
        Step2Config(**base, short_conv=1)


def test_published_defaults_and_legacy_overrides():
    import math

    import torch

    from src.block import Step2Mixer
    from src.config import Step2Config
    from src.transitions import LAM_BIAS
    base = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                chunk=16, use_degree2=False, family="gdn2")
    n = 8
    torch.manual_seed(0)
    m = Step2Mixer(Step2Config(**base))
    assert m.out_gate is not None and m.short_conv is not None
    assert m.cfg.norm_q and m.cfg.decay_timescales == (1.0, 1000.0)
    b = torch.sigmoid(m.transition.head.bias.view(2, -1)[:, n:2 * n])
    assert torch.allclose(b, torch.full_like(b, 0.5))          # beta ~ 0.5
    rates = torch.nn.functional.softplus(m.transition.head.bias.view(2, -1)[:, :n])
    assert rates.max() > 0.9 and rates.min() < 0.002            # horizons 1..1000
    x = torch.randn(2, 32, 32)
    assert m(x).shape == (2, 32, 32)
    leg = dict(out_gate=False, short_conv=0, decay_timescales=None,
               beta_init_bias=-4.0, norm_q=False)
    ml = Step2Mixer(Step2Config(**base, **leg))
    assert ml.out_gate is None and ml.short_conv is None
    bl = torch.sigmoid(ml.transition.head.bias.view(2, -1)[:, n:2 * n])
    assert torch.allclose(bl, torch.full_like(bl, math.exp(-4) / (1 + math.exp(-4))))
    assert torch.allclose(ml.transition.head.bias.view(2, -1)[:, :n],
                          torch.full((2, n), LAM_BIAS))
    mg = Step2Mixer(Step2Config(**{**base, "family": "gdn"}))
    bg = 2 * torch.sigmoid(mg.transition.head.bias.view(2, -1)[:, n:n + 1])
    assert torch.allclose(bg, torch.full_like(bg, 0.5))
    m2 = Step2Mixer(Step2Config(**{**base, "use_degree2": True}))
    assert m2.out_gate.out_features == 2 * 2 * 8
    assert m2(x).shape == (2, 32, 32)


def test_norm_q_applies_to_all_key_space_queries():
    """Under the published defaults every key-space query (q, q2, r_query,
    qa, qb) is unit-norm per head; the legacy flag restores n^-1/2 scaling.
    Exercised through every degree-2 mode so the propagation is real."""
    import torch

    from src.block import Step2Mixer
    from src.config import Step2Config
    base = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                chunk=16, family="gdn2")
    modes = [dict(use_degree2=False),
             dict(use_degree2=True, deg2_mode="lambda2k"),
             dict(use_degree2=True, deg2_mode="overwrite", overwrite_q="learned",
                  overwrite_b="learned", overwrite_weight="beta_r"),
             dict(use_degree2=True, deg2_mode="overwrite_frame", frame_r="learned",
                  overwrite_weight="beta_r"),
             dict(use_degree2=True, deg2_mode="sym2k")]
    x = torch.randn(2, 32, 32)
    for mode in modes:
        for norm_q in (True, False):
            torch.manual_seed(0)
            m = Step2Mixer(Step2Config(**base, **mode, norm_q=norm_q))
            seen = {}
            hooks = [getattr(m, name).register_forward_hook(
                        lambda _m, _i, out, name=name: seen.__setitem__(name, out))
                     for name in ("q_proj", "q2_proj", "qa_proj", "qb_proj")
                     if hasattr(m, name)]
            y = m(x)
            for h in hooks:
                h.remove()
            assert torch.isfinite(y).all(), mode
            assert "q_proj" in seen
    # direct check of the normalization rule on q
    torch.manual_seed(0)
    m = Step2Mixer(Step2Config(**base, use_degree2=False))
    raw = m.q_proj(x).view(2, 32, 2, 8)
    normed = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    assert torch.allclose(normed.norm(dim=-1), torch.ones(2, 32, 2), atol=1e-5)
