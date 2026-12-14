import pytest
import torch

from src.block import Backbone
from src.config import Step2Config
from src.effective import effective_read_loss, effective_reads_loop, transport_reads
from src.lm_tasks import (
    IGNORE,
    LADDER_KEYS,
    LADDER_VALS,
    LM_TASKS,
    infer_mqar_pairs,
    make_mqar_batch,
    mqar_read_targets,
)
from src.scan import scan_reference


def _rand_inputs(BH=3, L=37, n=8, gdn2=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(BH, L, n, generator=g)
    k = k / k.norm(dim=-1, keepdim=True)
    q = torch.randn(BH, L, n, generator=g)
    la = -0.2 * torch.rand(BH, L, n, generator=g)
    if gdn2:
        b = torch.rand(BH, L, n, generator=g)
        w, r = -k, b * k
    else:
        w = r = None
    return la, w, r, k, q


@pytest.mark.parametrize("L,chunk", [(37, 8), (16, 16), (5, 8), (64, 32), (33, 4)])
@pytest.mark.parametrize("gdn2", [True, False])
def test_chunked_transport_matches_loop(L, chunk, gdn2):
    la, w, r, k, q = _rand_inputs(L=L, gdn2=gdn2)
    R_loop = effective_reads_loop(la, w, r, k, q)
    R_chunk = transport_reads(la, w, r, k, q, chunk=chunk)
    assert R_chunk.shape == (3, L, L)
    assert torch.allclose(R_chunk, R_loop, atol=1e-5, rtol=1e-4)
    assert torch.equal(R_chunk.triu(1), torch.zeros_like(R_chunk))


def test_transport_reconstructs_scan_readout():
    la, w, r, k, q = _rand_inputs(L=40)
    v = torch.randn(3, 40, 5)
    y, _, _ = scan_reference(la, w, r, k, v, q)
    R = transport_reads(la, w, r, k, q, chunk=8)
    assert torch.allclose(R @ v, y, atol=1e-5, rtol=1e-4)


def test_transport_is_differentiable_through_transitions():
    la, w, r, k, q = _rand_inputs(L=20)
    la = la.clone().requires_grad_(True)
    R = transport_reads(la, w, r, k, q, chunk=8)
    R[:, 15, 2].sum().backward()
    g = la.grad
    # a read at (t=15, j=2) depends on transitions 3..15 only
    assert g[:, 3:16].abs().sum() > 0
    assert g[:, :3].abs().sum() == 0 and g[:, 16:].abs().sum() == 0


def test_mqar_read_targets_layout():
    gen = torch.Generator().manual_seed(3)
    x, t = make_mqar_batch(gen, 4, 64, num_pairs=6, n_keys=LADDER_KEYS,
                           n_vals=LADDER_VALS, n_noise=64)
    assert infer_mqar_pairs(x, LADDER_KEYS, LADDER_VALS) == 6
    tg = mqar_read_targets(x, t)
    B, nq = tg["qpos"].shape
    assert nq == 6
    for b in range(B):
        for i in range(nq):
            tq = tg["qpos"][b, i].item()
            assert t[b, tq] != IGNORE
            js = tg["jstar"][b, i].item()
            assert js % 2 == 1 and x[b, js - 1] == x[b, tq]      # key of the pair
            assert x[b, js] == t[b, tq]                          # carries the answer
            harm = tg["harm"][b, i].nonzero().flatten().tolist()
            safe = tg["safe"][b, i].nonzero().flatten().tolist()
            assert js not in harm and js not in safe
            assert all(j % 2 == 1 and j < 12 for j in harm + safe)
            assert all(x[b, j] != t[b, tq] for j in harm)
            assert all(x[b, j] == t[b, tq] for j in safe)
            assert len(harm) + len(safe) == 5


def test_effective_loss_penalizes_only_gated_harmful_reads():
    B, H, L, P, nq = 1, 1, 8, 3, 2
    R = torch.zeros(B, H, L, L)
    v = torch.ones(B, H, L, P)
    qpos = torch.tensor([[6, 7]])
    jstar = torch.tensor([[1, 3]])
    harm = torch.zeros(B, nq, L, dtype=torch.bool)
    safe = torch.zeros_like(harm)
    harm[0, 0, 3] = True
    safe[0, 0, 5] = True
    harm[0, 1, 1] = True
    harm[0, 1, 5] = True
    R[0, 0, 6, 1] = 1.0
    R[0, 0, 6, 3] = 0.5
    R[0, 0, 6, 5] = 0.9
    R[0, 0, 7, 3] = 0.0
    R[0, 0, 7, 1] = 0.7          # query 7: no correct read
    R.requires_grad_(True)
    tg = dict(qpos=qpos, jstar=jstar, harm=harm, safe=safe)
    loss, st = effective_read_loss(R, v, tg, tau=0.1)
    # only query 6 is gated on; its single harmful read is 0.5 relative to 1.0*sqrt(3)
    a = v.norm(dim=-1)[0, 0, 3]
    expected = (0.5 * a / (1.0 * a + 1e-6)) ** 2
    assert torch.allclose(loss, expected, atol=1e-6)
    assert st["alloc_gate_frac"] == 0.5
    loss.backward()
    g = R.grad[0, 0]
    assert g[6, 3] != 0
    assert g[6, 5] == 0 and g[6, 1] == 0           # safe / correct untouched
    assert g[7].abs().sum() == 0                    # gated-off query


def test_effective_loss_no_grad_through_amplitude_or_reference():
    B, H, L, P, nq = 2, 2, 12, 4, 3
    g = torch.Generator().manual_seed(0)
    R = torch.randn(B, H, L, L, generator=g).tril().requires_grad_(True)
    v = torch.randn(B, H, L, P, generator=g).requires_grad_(True)
    qpos = torch.tensor([[9, 10, 11]] * B)
    jstar = torch.tensor([[1, 3, 5]] * B)
    harm = torch.zeros(B, nq, L, dtype=torch.bool)
    harm[:, :, 1:8:2] = True
    harm[torch.arange(B)[:, None], torch.arange(nq)[None], jstar] = False
    safe = torch.zeros_like(harm)
    loss, _ = effective_read_loss(R, v, dict(qpos=qpos, jstar=jstar, harm=harm, safe=safe), tau=0.0)
    loss.backward()
    assert v.grad is None or v.grad.abs().sum() == 0
    gr = R.grad[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], qpos[:, None, :]]
    assert gr.gather(-1, jstar[:, None, :, None].expand(B, H, nq, 1)).abs().sum() == 0


def _cfg(**kw):
    base = dict(d_model=32, n_blocks=2, n_heads=2, head_dim=8, key_dim=16,
                gen_width=16, vocab=LADDER_KEYS + LADDER_VALS + 64, input_dim=None,
                out_dim=LADDER_KEYS + LADDER_VALS + 64, family="gdn2",
                use_degree2=False, scan_impl="chunked", chunk=16)
    return Step2Config(**{**base, **kw})


def test_mixer_integration_and_forward_invariance():
    torch.manual_seed(0)
    task = LM_TASKS["mqar16"]
    gen = torch.Generator().manual_seed(1)
    x, t = task.make_batch(gen, 2, 64)
    m_eff = Backbone(_cfg(alloc_mode="effective", alloc_weight=1.0, alloc_chunk=8))
    m_base = Backbone(_cfg())
    m_base.load_state_dict(m_eff.state_dict())
    m_eff.train()
    m_base.train()
    m_eff.set_read_targets(task.read_targets(x, t))
    y_eff = m_eff(x)
    y_base = m_base(x)
    assert torch.allclose(y_eff, y_base, atol=1e-6)
    aux = m_eff.auxiliary_loss()
    assert aux.requires_grad and aux.item() >= 0
    stats = m_eff.auxiliary_metrics()
    for key in ("alloc_rho_eff", "alloc_mass_ratio", "alloc_interf",
                "alloc_gate_frac", "alloc_safe_mass"):
        assert key in stats
    aux.backward()
    assert m_eff.blocks[0].mixer.q_proj.weight.grad is not None
    # no targets / eval mode -> no term
    m_eff.set_read_targets(None)
    m_eff(x)
    assert m_eff.auxiliary_loss().item() == 0.0
    assert m_eff.auxiliary_metrics() == {}


def test_config_validation():
    with pytest.raises(ValueError):
        _cfg(alloc_mode="effective", alloc_tau=-1.0)
    with pytest.raises(ValueError):
        _cfg(alloc_mode="bogus")
    assert _cfg(alloc_mode="effective", alloc_weight=0.5).alloc_tau == 0.1
    assert _cfg(alloc_mode="effective", alloc_eff_form="signed").alloc_eff_form == "signed"


def test_fraction_form_is_scale_invariant_and_selective():
    B, H, L, P, nq = 2, 2, 12, 4, 3
    g = torch.Generator().manual_seed(1)
    R0 = torch.randn(B, H, L, L, generator=g).tril()
    v = torch.rand(B, H, L, P, generator=g) + 0.5
    qpos = torch.tensor([[9, 10, 11]] * B)
    jstar = torch.tensor([[1, 3, 5]] * B)
    harm = torch.zeros(B, nq, L, dtype=torch.bool)
    harm[:, :, 1:8:2] = True
    harm[torch.arange(B)[:, None], torch.arange(nq)[None], jstar] = False
    tg = dict(qpos=qpos, jstar=jstar, harm=harm, safe=torch.zeros_like(harm))
    l1, _ = effective_read_loss(R0, v, tg, tau=0.0, form="fraction")
    l3, _ = effective_read_loss(3.0 * R0, v, tg, tau=0.0, form="fraction")
    assert torch.allclose(l1, l3, atol=1e-6)
    assert 0.0 < l1.item() < 1.0
    R = R0.clone().requires_grad_(True)
    loss, _ = effective_read_loss(R, v, tg, tau=0.0, form="fraction")
    loss.backward()
    # uniform scaling is not a descent direction: <grad, R> == 0
    assert abs((R.grad * R0).sum().item()) < 1e-5
    # the correct read is pushed UP (grad has the opposite sign of R there)
    gq = R.grad[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], qpos[:, None, :]]
    Rq = R0[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], qpos[:, None, :]]
    jj = jstar[:, None, :, None].expand(B, H, nq, 1)
    assert ((gq.gather(-1, jj) * Rq.gather(-1, jj)) <= 0).all()
    # the relative form is NOT scale invariant
    r1, _ = effective_read_loss(R0, v, tg, tau=0.0, form="relative")
    r3, _ = effective_read_loss(3.0 * R0, v, tg, tau=0.0, form="relative")
    assert torch.allclose(r1, r3, rtol=1e-3)     # ratio to sg(M*) is scale-free at fixed scale...
    Rs = R0.clone().requires_grad_(True)
    lr_, _ = effective_read_loss(Rs, v, tg, tau=0.0, form="relative")
    lr_.backward()
    assert (Rs.grad * R0).sum().item() > 0        # ...but uniform shrinkage does lower it
    with pytest.raises(ValueError):
        effective_read_loss(R0, v, tg, form="bogus")
    with pytest.raises(ValueError):
        _cfg(alloc_mode="effective", alloc_eff_form="bogus")


def test_signed_form_matches_readout_and_cancels():
    """||Σ_H R v||² / ||R_* v_*||²: scale-free, sign-sensitive, junk-immune."""
    B, H, L, P, nq = 1, 1, 8, 3, 1
    qpos = torch.tensor([[7]])
    jstar = torch.tensor([[1]])
    harm = torch.zeros(B, nq, L, dtype=torch.bool)
    harm[0, 0, 3] = True
    harm[0, 0, 5] = True
    tg = dict(qpos=qpos, jstar=jstar, harm=harm, safe=torch.zeros_like(harm))
    R = torch.zeros(B, H, L, L)
    R[0, 0, 7, 1] = 1.0
    R[0, 0, 7, 3] = 0.4
    R[0, 0, 7, 5] = 0.4
    v_align = torch.zeros(B, H, L, P)
    v_align[0, 0, 1] = torch.tensor([1.0, 0.0, 0.0])
    v_align[0, 0, 3] = torch.tensor([1.0, 0.0, 0.0])
    v_align[0, 0, 5] = torch.tensor([1.0, 0.0, 0.0])
    v_opp = v_align.clone()
    v_opp[0, 0, 5] = torch.tensor([-1.0, 0.0, 0.0])
    # aligned harms: η = 0.8 v, σ = 1.0 v → 0.64; opposite: η = 0
    l_align, _ = effective_read_loss(R, v_align, tg, tau=0.0, form="signed")
    l_opp, _ = effective_read_loss(R, v_opp, tg, tau=0.0, form="signed")
    assert l_align.item() == pytest.approx(0.64, abs=1e-5)
    assert l_opp.item() == pytest.approx(0.0, abs=1e-6)
    # fraction form cannot see the cancellation (uses |R|)
    f_align, _ = effective_read_loss(R, v_align, tg, tau=0.0, form="fraction")
    f_opp, _ = effective_read_loss(R, v_opp, tg, tau=0.0, form="fraction")
    assert torch.allclose(f_align, f_opp, atol=1e-6)
    # scale invariance; uniform scale is not a descent direction
    l3, _ = effective_read_loss(3.0 * R, v_align, tg, tau=0.0, form="signed")
    assert torch.allclose(l_align, l3, atol=1e-6)
    Rs = R.clone().requires_grad_(True)
    effective_read_loss(Rs, v_align, tg, tau=0.0, form="signed")[0].backward()
    assert abs((Rs.grad * R).sum().item()) < 1e-5
    # junk |R| on a non-harm position cannot dilute the signed ratio
    R_junk = R.clone()
    R_junk[0, 0, 7, 2] = 10.0
    v_junk = v_align.clone()
    v_junk[0, 0, 2] = torch.tensor([0.0, 1.0, 0.0])
    l_junk, _ = effective_read_loss(R_junk, v_junk, tg, tau=0.0, form="signed")
    f_junk, _ = effective_read_loss(R_junk, v_junk, tg, tau=0.0, form="fraction")
    assert torch.allclose(l_junk, l_align, atol=1e-6)
    assert f_junk.item() < f_align.item()
    # v is detached; correct R is pushed up, harm down
    v = v_align.clone().requires_grad_(True)
    Rg = R.clone().requires_grad_(True)
    effective_read_loss(Rg, v, tg, tau=0.0, form="signed")[0].backward()
    assert v.grad is None or v.grad.abs().sum() == 0
    assert Rg.grad[0, 0, 7, 1].item() < 0          # grow R_*
    assert Rg.grad[0, 0, 7, 3].item() > 0          # shrink aligned harm


def test_signed_form_is_scale_invariant_and_rewards_cancellation():
    B, H, L, P, nq = 1, 1, 12, 4, 1
    R = torch.zeros(B, H, L, L)
    v = torch.zeros(B, H, L, P)
    qpos = torch.tensor([[10]])
    jstar = torch.tensor([[1]])
    harm = torch.zeros(B, nq, L, dtype=torch.bool)
    harm[0, 0, 3] = True
    harm[0, 0, 5] = True
    tg = dict(qpos=qpos, jstar=jstar, harm=harm, safe=torch.zeros_like(harm))
    v[0, 0, 1] = torch.tensor([1.0, 0, 0, 0])
    v[0, 0, 3] = torch.tensor([0, 1.0, 0, 0])
    v[0, 0, 5] = torch.tensor([0, 1.0, 0, 0])
    R[0, 0, 10, 1] = 1.0
    R[0, 0, 10, 3] = 0.5
    R[0, 0, 10, 5] = -0.5     # harms cancel exactly
    l_cancel, st = effective_read_loss(R, v, tg, tau=0.0, form="signed")
    assert torch.allclose(l_cancel, torch.tensor(0.0), atol=1e-6)
    R[0, 0, 10, 5] = 0.5                                                   # now they add
    l_add, _ = effective_read_loss(R, v, tg, tau=0.0, form="signed")
    assert torch.allclose(l_add, torch.tensor(1.0), atol=1e-5)             # |0.5+0.5|^2 / 1^2
    l_scaled, _ = effective_read_loss(3.0 * R, v, tg, tau=0.0, form="signed")
    assert torch.allclose(l_scaled, l_add, atol=1e-5)
    Rg = R.clone().requires_grad_(True)
    loss, _ = effective_read_loss(Rg, v, tg, tau=0.0, form="signed")
    loss.backward()
    assert abs((Rg.grad * R).sum().item()) < 1e-5                          # no uniform-scale descent
    assert Rg.grad[0, 0, 10, 1] < 0                                        # correct read pushed up
    assert Rg.grad[0, 0, 10, 3] > 0 and Rg.grad[0, 0, 10, 5] > 0           # harms pushed down
    assert _cfg(alloc_mode="effective", alloc_eff_form="signed").alloc_eff_form == "signed"


def test_sfrac_is_bounded_scale_invariant_signed_share():
    B, H, L, P, nq = 2, 2, 12, 4, 3
    g = torch.Generator().manual_seed(2)
    R = torch.randn(B, H, L, L, generator=g).tril()
    v = torch.randn(B, H, L, P, generator=g)
    qpos = torch.tensor([[9, 10, 11]] * B)
    jstar = torch.tensor([[1, 3, 5]] * B)
    harm = torch.zeros(B, nq, L, dtype=torch.bool)
    harm[:, :, 1:8:2] = True
    harm[torch.arange(B)[:, None], torch.arange(nq)[None], jstar] = False
    tg = dict(qpos=qpos, jstar=jstar, harm=harm, safe=torch.zeros_like(harm))
    l1, _ = effective_read_loss(R, v, tg, tau=0.0, form="sfrac")
    l3, _ = effective_read_loss(3.0 * R, v, tg, tau=0.0, form="sfrac")
    ls, _ = effective_read_loss(R, v, tg, tau=0.0, form="signed")
    assert 0.0 < l1.item() < 1.0 and torch.allclose(l1, l3, atol=1e-6)
    assert ls.item() > l1.item()                    # ratio r vs r/(1+r) per query
    Rg = R.clone().requires_grad_(True)
    loss, _ = effective_read_loss(Rg, v, tg, tau=0.0, form="sfrac")
    loss.backward()
    assert abs((Rg.grad * R).sum().item()) < 1e-5
