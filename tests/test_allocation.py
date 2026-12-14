import pytest
import torch

from src.allocation import allocation_geometry_loss
from src.block import Backbone, Step2Mixer
from src.config import Step2Config


def small_cfg(**kw):
    base = dict(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                chunk=16, n_blocks=2, input_dim=2, out_dim=1,
                use_checkpoint=False, use_degree2=False, family="gdn2")
    base.update(kw)
    return Step2Config(**base)


def _unit(vec):
    return vec / vec.norm().clamp_min(1e-6)


def pair_kv(k1, k2, v1, v2):
    """Two writes, shapes [1, 2, 1, dim]. Keys are L2-normalized."""
    k = torch.stack([_unit(k1), _unit(k2)]).view(1, 2, 1, -1)
    v = torch.stack([v1, v2]).view(1, 2, 1, -1)
    return k, v


def test_identical_content_does_not_pull_keys_together():
    """Collision-only: c=1 => loss=0 for any address overlap. Sharing an
    address is allowed, not required — that was the ignition-killing force."""
    v = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k_same = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k_orth = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    loss_overlap, _ = allocation_geometry_loss(*pair_kv(k_same, k_same, v, v), 2)
    loss_orth, _ = allocation_geometry_loss(*pair_kv(k_same, k_orth, v, v), 2)
    assert loss_overlap.item() == pytest.approx(0.0, abs=1e-5)
    assert loss_orth.item() == pytest.approx(0.0, abs=1e-5)


def test_distinct_content_prefers_separation():
    v1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    v2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    k_same = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k_orth = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    loss_overlap, _ = allocation_geometry_loss(
        *pair_kv(k_same, k_same, v1, v2), 2)
    loss_orth, _ = allocation_geometry_loss(
        *pair_kv(k_same, k_orth, v1, v2), 2)
    assert loss_orth < loss_overlap
    assert loss_orth.item() == pytest.approx(0.0, abs=1e-6)


def test_opposite_values_are_not_substitutes():
    v1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k_same = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k_orth = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k, v = pair_kv(k_same, k_same, v1, -v1)
    _, stats = allocation_geometry_loss(k, v, 2)
    assert stats["alloc_safe_overlap"].item() == pytest.approx(0.0, abs=1e-6)
    loss_overlap, _ = allocation_geometry_loss(k, v, 2)
    loss_orth, _ = allocation_geometry_loss(
        *pair_kv(k_same, k_orth, v1, -v1), 2)
    assert loss_orth < loss_overlap
    assert loss_orth.item() == pytest.approx(0.0, abs=1e-6)


def test_key_sign_invariance():
    k1 = torch.tensor([0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k2 = torch.tensor([0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0])
    v1 = torch.tensor([1.0, 0.5, 0.0, 0.0])
    v2 = torch.tensor([0.2, 1.0, 0.0, 0.0])
    k, v = pair_kv(k1, k2, v1, v2)
    loss, stats = allocation_geometry_loss(k, v, 2)
    loss_neg, stats_neg = allocation_geometry_loss(-k, v, 2)
    assert torch.allclose(loss, loss_neg)
    assert torch.allclose(stats["alloc_key_overlap"],
                          stats_neg["alloc_key_overlap"])


def test_value_stopgrad_helper():
    k = torch.randn(2, 8, 2, 4, requires_grad=True)
    k = torch.nn.functional.normalize(k, dim=-1)
    k.retain_grad()
    v = torch.randn(2, 8, 2, 6, requires_grad=True)
    loss, _ = allocation_geometry_loss(k, v, chunk=4)
    loss.backward()
    assert k.grad is not None and k.grad.abs().max() > 0
    assert v.grad is None


def test_value_stopgrad_mixer():
    cfg = small_cfg(alloc_mode="pairwise", alloc_weight=1e-2, n_blocks=1)
    mixer = Step2Mixer(cfg)
    mixer.train()
    x = torch.randn(2, 16, cfg.d_model)
    mixer(x)
    mixer._alloc_loss.backward()
    assert mixer.k_proj.weight.grad is not None
    assert mixer.k_proj.weight.grad.abs().max() > 0
    assert mixer.v_proj.weight.grad is None
    assert mixer.write_gate.weight.grad is None
    assert mixer.write_gate.bias.grad is None
    model = Backbone(cfg)
    model.train()
    model(torch.randn(2, 16, 2))
    model.auxiliary_loss().backward()
    m0 = model.blocks[0].mixer
    assert m0.k_proj.weight.grad is not None and m0.k_proj.weight.grad.abs().max() > 0
    assert m0.v_proj.weight.grad is None
    assert m0.write_gate.weight.grad is None


def test_alloc_does_not_change_forward():
    torch.manual_seed(0)
    cfg_none = small_cfg(alloc_mode="none")
    cfg_pair = small_cfg(alloc_mode="pairwise", alloc_weight=1e-2)
    m_none = Backbone(cfg_none)
    m_pair = Backbone(cfg_pair)
    m_pair.load_state_dict(m_none.state_dict())
    x = torch.randn(3, 16, 2)
    m_none.train()
    m_pair.train()
    assert torch.equal(m_none(x), m_pair(x))
    m_none.eval()
    m_pair.eval()
    assert torch.equal(m_none(x), m_pair(x))


def test_auxiliary_loss_integration():
    x = torch.randn(2, 16, 2)
    enabled = Backbone(small_cfg(alloc_mode="pairwise", alloc_weight=1e-2))
    enabled.train()
    pred = enabled(x)
    aux = enabled.auxiliary_loss()
    assert pred.shape == (2, 16, 1)
    assert aux.ndim == 0
    assert torch.isfinite(aux)
    assert aux.item() >= 0
    assert aux.requires_grad
    disabled = Backbone(small_cfg(alloc_mode="none"))
    disabled.train()
    disabled(x)
    aux0 = disabled.auxiliary_loss()
    assert aux0.item() == 0.0
    weighted_off = Backbone(small_cfg(alloc_mode="pairwise", alloc_weight=0.0))
    weighted_off.train()
    weighted_off(x)
    assert weighted_off.auxiliary_loss().item() == 0.0


def test_alloc_causality():
    torch.manual_seed(1)
    model = Backbone(small_cfg(alloc_mode="pairwise", alloc_weight=1e-2)).eval()
    x = torch.randn(2, 32, 2)
    y = model(x)
    x2 = x.clone()
    x2[:, 20:] += 1.0
    y2 = model(x2)
    assert torch.equal(y[:, :20], y2[:, :20])
    assert (y[:, 20:] - y2[:, 20:]).abs().max() > 0


def test_config_rejects_alloc():
    with pytest.raises(ValueError, match="alloc_mode"):
        small_cfg(alloc_mode="full")
    with pytest.raises(ValueError, match="alloc_weight"):
        small_cfg(alloc_weight=-1e-3)
    with pytest.raises(ValueError, match="alloc_chunk"):
        small_cfg(alloc_chunk=1)
    with pytest.raises(ValueError, match="alloc_mode"):
        small_cfg(family="attention", use_degree2=False, alloc_mode="pairwise")


def test_remainder_chunk_is_included():
    """L=5, C=3: tail pair (positions 3,4) must contribute to the mean."""
    n, P = 4, 3
    k = torch.zeros(1, 5, 1, n)
    v = torch.zeros(1, 5, 1, P)
    # first chunk: overlapping keys, orthogonal values -> a=1, c=0, coll=1
    k[0, :3, 0, 0] = 1.0
    v[0, 0, 0, 0] = 1.0
    v[0, 1, 0, 1] = 1.0
    v[0, 2, 0, 2] = 1.0
    # remainder: overlapping keys, identical values -> a=1, c=1, coll=0
    k[0, 3:, 0, 0] = 1.0
    v[0, 3:, 0, 0] = 1.0
    loss_all, _ = allocation_geometry_loss(k, v, chunk=3)
    loss_head, _ = allocation_geometry_loss(k[:, :3], v[:, :3], chunk=3)
    loss_tail, _ = allocation_geometry_loss(k[:, 3:], v[:, 3:], chunk=3)
    # 3 pairs in the head (coll=1) + 1 pair in the tail (coll=0) => 0.75
    assert loss_all.item() == pytest.approx(0.75, abs=1e-5)
    assert loss_head.item() == pytest.approx(1.0, abs=1e-5)
    assert loss_tail.item() == pytest.approx(0.0, abs=1e-5)


def test_short_sequence_is_zero():
    k = torch.nn.functional.normalize(torch.randn(2, 1, 2, 4), dim=-1)
    v = torch.randn(2, 1, 2, 3)
    loss, stats = allocation_geometry_loss(k, v, chunk=8)
    assert loss.item() == 0.0
    assert stats["alloc_loss"].item() == 0.0


def test_zero_target_is_pure_orthogonality():
    # With target="zero", identical content no longer buys shared addresses:
    # the loss prefers orthogonal keys even for identical values.
    v = torch.tensor([1.0, 0.0, 0.0, 0.0])
    k_same = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k_orth = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    loss_overlap, stats = allocation_geometry_loss(
        *pair_kv(k_same, k_same, v, v), 2, target="zero")
    loss_orth, _ = allocation_geometry_loss(
        *pair_kv(k_same, k_orth, v, v), 2, target="zero")
    assert loss_orth < loss_overlap
    assert loss_orth.item() == pytest.approx(0.0, abs=1e-6)
    assert stats["alloc_safe_overlap"].item() == pytest.approx(0.0, abs=1e-6)
    assert stats["alloc_fragmentation"].item() == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        allocation_geometry_loss(*pair_kv(k_same, k_same, v, v), 2,
                                 target="bogus")


def test_config_alloc_target():
    cfg = small_cfg(alloc_mode="pairwise", alloc_weight=0.1,
                    alloc_target="zero")
    assert cfg.alloc_target == "zero"
    with pytest.raises(ValueError):
        small_cfg(alloc_target="bogus")


def _allocation_loss_loop(k, v, chunk, eps=1e-6, target="confusability"):
    """The original per-chunk Python-loop implementation, kept as the
    reference for the batched/masked version in src/allocation.py."""
    B, L, H, _ = k.shape
    zero = k.new_zeros(())
    if L < 2:
        return zero, {}
    vhat = v.detach()
    vhat = vhat / (vhat.norm(dim=-1, keepdim=True) + eps)
    loss_sum, n_pairs = zero, 0
    sums = {"addr": zero, "safe": zero, "coll": zero, "frag": zero}
    for start in range(0, L, chunk):
        k_c, v_c = k[:, start:start + chunk], vhat[:, start:start + chunk]
        C = k_c.shape[1]
        if C < 2:
            continue
        k_h, v_h = k_c.transpose(1, 2), v_c.transpose(1, 2)
        addr = torch.matmul(k_h, k_h.transpose(-1, -2)).square()
        safe = torch.matmul(v_h, v_h.transpose(-1, -2)).clamp_min(0).square()
        if target == "zero":
            safe = torch.zeros_like(safe)
        mask = torch.tril(torch.ones(C, C, dtype=torch.bool), diagonal=-1)
        a, c = addr[..., mask], safe[..., mask]
        loss_sum = loss_sum + (a * (1 - c)).sum()
        sums["addr"] = sums["addr"] + a.sum()
        sums["safe"] = sums["safe"] + c.sum()
        sums["coll"] = sums["coll"] + (a * (1 - c)).sum()
        sums["frag"] = sums["frag"] + ((1 - a) * c).sum()
        n_pairs += a.numel()
    if n_pairs == 0:
        return zero, {}
    loss = loss_sum / n_pairs
    return loss, {"alloc_key_overlap": sums["addr"] / n_pairs,
                  "alloc_safe_overlap": sums["safe"] / n_pairs,
                  "alloc_collision": sums["coll"] / n_pairs,
                  "alloc_fragmentation": sums["frag"] / n_pairs,
                  "alloc_loss": loss.detach()}


@pytest.mark.parametrize("L,chunk", [(64, 16), (70, 16), (33, 64), (5, 3),
                                     (2, 2), (17, 8)])
@pytest.mark.parametrize("target", ["confusability", "zero"])
def test_batched_matches_loop_reference(L, chunk, target):
    torch.manual_seed(L * 7 + chunk)
    B, H, n, P = 2, 3, 8, 5
    k = torch.nn.functional.normalize(torch.randn(B, L, H, n), dim=-1)
    k.requires_grad_(True)
    v = torch.randn(B, L, H, P)
    loss, stats = allocation_geometry_loss(k, v, chunk, target=target)
    k_ref = k.detach().clone().requires_grad_(True)
    loss_ref, stats_ref = _allocation_loss_loop(k_ref, v, chunk, target=target)
    assert loss.item() == pytest.approx(loss_ref.item(), abs=1e-6, rel=1e-5)
    for key in stats_ref:
        assert stats[key].item() == pytest.approx(
            stats_ref[key].item(), abs=1e-6, rel=1e-5), key
    loss.backward()
    loss_ref.backward()
    assert torch.allclose(k.grad, k_ref.grad, atol=1e-6, rtol=1e-5)


def test_batched_loss_has_no_value_grad():
    k = torch.nn.functional.normalize(torch.randn(1, 8, 1, 4), dim=-1)
    v = torch.randn(1, 8, 1, 3, requires_grad=True)
    loss, _ = allocation_geometry_loss(k, v, 4)
    assert not loss.requires_grad or v.grad is None
    k2 = k.clone().requires_grad_(True)
    loss2, _ = allocation_geometry_loss(k2, v, 4)
    loss2.backward()
    assert v.grad is None


def test_mse_form_is_the_original_objective():
    torch.manual_seed(3)
    B, L, H, n, P = 2, 12, 2, 4, 3
    k = torch.nn.functional.normalize(torch.randn(B, L, H, n), dim=-1)
    v = torch.randn(B, L, H, P)
    loss_c, _ = allocation_geometry_loss(k, v, 6)
    loss_m, stats = allocation_geometry_loss(k, v, 6, form="mse")
    # direct recomputation of E[(a - c)^2] over strict causal pairs per chunk
    vh = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
    tot, cnt = 0.0, 0
    for s0 in range(0, L, 6):
        kc, vc = k[:, s0:s0 + 6].transpose(1, 2), vh[:, s0:s0 + 6].transpose(1, 2)
        a = (kc @ kc.transpose(-1, -2)).square()
        c = (vc @ vc.transpose(-1, -2)).clamp_min(0).square()
        m = torch.ones(6, 6, dtype=torch.bool).tril(-1)
        tot += ((a - c).square())[..., m].sum().item()
        cnt += a[..., m].numel()
    assert loss_m.item() == pytest.approx(tot / cnt, rel=1e-5)
    assert loss_m.item() != pytest.approx(loss_c.item())
    assert stats["alloc_collision"].item() >= 0
    with pytest.raises(ValueError):
        allocation_geometry_loss(k, v, 6, form="huber")
    with pytest.raises(ValueError, match="alloc_form"):
        small_cfg(alloc_form="huber")


from src.allocation import readside_harm_loss  # noqa: E402


def _unit_rows(*vecs):
    return torch.stack([_unit(torch.tensor(v, dtype=torch.float32)) for v in vecs])


def test_readside_penalizes_only_harmful_collisions():
    # two writes; q_0 overlaps k_1
    k = _unit_rows([1, 0, 0, 0], [1, 0, 0, 0]).view(1, 2, 1, 4)
    q = _unit_rows([1, 0, 0, 0], [0, 1, 0, 0]).view(1, 2, 1, 4)
    v_diff = torch.tensor([[1., 0.], [0., 1.]]).view(1, 2, 1, 2)
    v_same = torch.tensor([[1., 0.], [1., 0.]]).view(1, 2, 1, 2)
    loss_diff, st = readside_harm_loss(q, k, v_diff, chunk=2)
    loss_same, _ = readside_harm_loss(q, k, v_same, chunk=2)
    assert loss_diff.item() > 0.4                 # q_0.k_1 = 1, harmful
    assert loss_same.item() == pytest.approx(0.0, abs=1e-5)   # safe overlap: free (eps in cos)
    assert st["alloc_self_read"].item() == pytest.approx(0.5, abs=1e-6)  # (1 + 0)/2
    # orthogonal query kills the penalty even when values differ
    q_orth = _unit_rows([0, 0, 1, 0], [0, 0, 0, 1]).view(1, 2, 1, 4)
    loss_orth, _ = readside_harm_loss(q_orth, k, v_diff, chunk=2)
    assert loss_orth.item() == pytest.approx(0.0, abs=1e-6)


def test_readside_query_offset_uses_previous_position():
    # write at t=1 with address e0; q at t=0 is e0 (offset 1 -> harmful with
    # write t=2's address e0), q at t=1 is e1 (offset 0 -> harmless)
    k = _unit_rows([0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]).view(1, 3, 1, 4)
    q = _unit_rows([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]).view(1, 3, 1, 4)
    v = torch.tensor([[1., 0.], [0., 1.], [1., 0.]]).view(1, 3, 1, 2)
    l0, _ = readside_harm_loss(q, k, v, chunk=3, query_offset=0)
    l1, _ = readside_harm_loss(q, k, v, chunk=3, query_offset=1)
    # offset 0: q_1=e1 vs k_2=e0 -> 0; q_2=e2 vs k_1=e0 -> 0 ; q_0=e0 vs k_1,k_2 -> harmful only if values differ:
    # v_0 != v_1 (harm, q_0.k_1 = 1), v_0 == v_2 (safe)
    assert l0.item() > 0
    # offset 1: q for write 1 is q_0=e0, write 2 is q_1=e1; harmful: (i=1, j=2): q_0.k_2 = 1 with v_1 != v_2
    assert l1.item() > 0
    assert l0.item() != pytest.approx(l1.item())


def test_readside_write_weight_and_grads():
    torch.manual_seed(0)
    B, L, H, n, P = 2, 16, 2, 4, 3
    q = torch.nn.functional.normalize(torch.randn(B, L, H, n), dim=-1).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, L, H, n), dim=-1).requires_grad_(True)
    v = torch.randn(B, L, H, P).requires_grad_(True)
    loss, _ = readside_harm_loss(q, k, v, chunk=8)
    loss.backward()
    assert q.grad is not None and k.grad is not None and v.grad is None
    # a write with zero magnitude cannot be harmful
    v0 = v.detach().clone()
    v0[:, 5] = 0
    lw, _ = readside_harm_loss(q.detach(), k.detach(), v0, chunk=8, write_weight=True)
    lu, _ = readside_harm_loss(q.detach(), k.detach(), v0, chunk=8, write_weight=False)
    assert lw.item() != pytest.approx(lu.item())


def test_readside_mixer_integration():
    torch.manual_seed(0)
    cfg_on = small_cfg(alloc_mode="readside", alloc_weight=1e-2, alloc_query_offset=1)
    cfg_off = small_cfg()
    m_on, m_off = Backbone(cfg_on), Backbone(cfg_off)
    m_off.load_state_dict(m_on.state_dict())
    x = torch.randn(2, 32, 2)
    m_on.train()
    m_off.train()
    assert torch.allclose(m_on(x), m_off(x))
    aux = m_on.auxiliary_loss()
    assert aux.item() > 0 and m_off.auxiliary_loss().item() == 0
    aux.backward()
    assert m_on.blocks[0].mixer.q_proj.weight.grad is not None
    assert m_on.blocks[0].mixer.k_proj.weight.grad is not None
    with pytest.raises(ValueError):
        small_cfg(alloc_mode="readside", alloc_query_offset=-1)


def test_readside_scale_stats_and_relative_form():
    k = _unit_rows([1, 0, 0, 0], [1, 0, 0, 0]).view(1, 2, 1, 4)
    q = _unit_rows([1, 0, 0, 0], [0, 1, 0, 0]).view(1, 2, 1, 4)
    v = torch.tensor([[1., 0.], [0., 1.]]).view(1, 2, 1, 2)
    loss, st = readside_harm_loss(q, k, v, chunk=2)
    # R = [[1, 1], [0, 0]]: self |R_ii| mean 0.5; harmful |R_ij|: (0,1)=1,(1,0)=0 -> 0.5
    assert st["alloc_self_abs"].item() == pytest.approx(0.5, abs=1e-6)
    assert st["alloc_harm_abs"].item() == pytest.approx(0.5, abs=1e-6)
    assert st["alloc_harm_ratio"].item() == pytest.approx(1.0, abs=1e-4)
    # relative form divides by |R_ii|: pair (0,1) -> (1/1)^2 = 1, pair (1,0) -> 0 -> mean 0.5
    loss_rel, _ = readside_harm_loss(q, k, v, chunk=2, relative=True)
    assert loss_rel.item() == pytest.approx(0.5, abs=1e-4)
    # scaling k down changes the plain loss but not the relative one
    loss_small, _ = readside_harm_loss(q, 0.5 * k, v, chunk=2)
    loss_rel_small, _ = readside_harm_loss(q, 0.5 * k, v, chunk=2, relative=True)
    assert loss_small.item() == pytest.approx(0.25 * loss.item(), rel=1e-4)
    assert loss_rel_small.item() == pytest.approx(loss_rel.item(), rel=1e-3)
    assert small_cfg(alloc_mode="readside", alloc_relative=True).alloc_relative
