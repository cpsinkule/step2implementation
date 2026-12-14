"""50-step single-batch overfit per family: loss must at least halve, no NaNs."""
import pytest
import torch

from src.block import Backbone, param_groups
from src.config import Step2Config
from src.tasks import final_mse, make_signed_area_batch


@pytest.mark.parametrize("family,use_degree2",
                         [("mamba2", False), ("gdn2", True), ("gdn2", False),
                          ("attention", False)])
def test_overfit_single_batch(family, use_degree2):
    torch.manual_seed(0)
    cfg = Step2Config(d_model=32, n_heads=2, key_dim=8, head_dim=8, gen_width=16,
                      chunk=32, n_blocks=2, input_dim=2, out_dim=1,
                      family=family, use_degree2=use_degree2, use_checkpoint=False)
    model = Backbone(cfg)
    gen = torch.Generator().manual_seed(1)
    x, target = make_signed_area_batch(gen, B=8, L=64)
    opt = torch.optim.AdamW(param_groups(model, 0.01), lr=5e-3, betas=(0.9, 0.95))
    losses = []
    for _ in range(50):
        loss = final_mse(model(x), target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        assert torch.isfinite(loss), "non-finite loss"
        losses.append(loss.item())
    early = sum(losses[:10]) / 10
    late = sum(losses[-10:]) / 10
    assert late < 0.5 * early, f"no overfit: first10={early:.4f} last10={late:.4f}"
