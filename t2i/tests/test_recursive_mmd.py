"""Routing/output/gradient invariants and exact inference budgets."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from t2i.recursive.model import RecursiveMMDiT
from t2i.recursive.objective import euler_sample, training_loss
from t2i.recursive.schedule import DepthSchedule, linear_depths


def small_model(num_blocks=1):
    torch.manual_seed(7)
    model = RecursiveMMDiT(
        image_size=16,
        patch_size=8,
        hidden_size=16,
        num_heads=2,
        head_dim=8,
        mlp_ratio=2,
        pca_channels=4,
        text_dim=12,
        text_preamble_depth=2,
        num_blocks=num_blocks,
    )
    # Nontrivial weights expose indexing and gradient bugs hidden by zero output init.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "modulation" in name or "adaLN" in name or name.startswith("final."):
                p.normal_(std=0.05)
    return model


def inputs(batch=5):
    return (
        torch.randn(batch, 3, 16, 16),
        torch.randn(batch, 6, 12),
        torch.tensor([[1, 1, 1, 1, 0, 0]]).expand(batch, -1),
        torch.linspace(0.1, 0.9, batch),
    )


@pytest.mark.parametrize("steps", [20, 50, 100, 250])
def test_exact_budget_and_training_boundaries(steps):
    plan = DepthSchedule(8, steps)
    assert sum(plan.depths) == 8 * steps
    assert min(plan.depths) == 4 and max(plan.depths) == 12
    assert plan.route(torch.tensor(plan.grid[:-1])) == tuple(plan.depths)
    assert np.isclose(sum(plan.manifest()["probabilities"]), 1)
    for i, boundary in enumerate(plan.boundaries[1:-1]):
        assert plan.route(torch.tensor([boundary - 1e-6, boundary + 1e-6])) == tuple(
            plan.bucket_depths[i : i + 2]
        )


def test_shared_prefix_matches_individual_outputs_and_gradients():
    model = small_model()
    reference = copy.deepcopy(model)
    x, text, mask, t = inputs()
    depths = (4, 12, 7, 4, 9)
    actual = model(x, text, mask, t, depths)
    expected = torch.cat(
        [
            reference(x[i : i + 1], text[i : i + 1], mask[i : i + 1], t[i : i + 1], depths[i])
            for i in range(len(x))
        ]
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=3e-4, msg=name)


def test_only_requested_passes_and_single_exit_per_image():
    model = small_model()
    x, text, mask, t = inputs()
    passes = []
    exits = []
    h1 = model.block.register_forward_pre_hook(lambda m, args: passes.append(len(args[0])))
    h2 = model.final.register_forward_pre_hook(lambda m, args: exits.append(len(args[0])))
    depths = (4, 12, 7, 4, 9)
    model(x, text, mask, t, depths)
    assert sum(passes) == sum(depths) and len(passes) == max(depths)
    assert sum(exits) == len(x)
    h1.remove()
    h2.remove()


def test_prompt_mask_invariance():
    model = small_model()
    x, text, mask, t = inputs()
    changed = text.clone()
    changed[:, 4:] = torch.randn_like(changed[:, 4:]) * 100
    torch.testing.assert_close(model(x, text, mask, t, 4), model(x, changed, mask, t, 4))
    null = torch.zeros_like(mask)
    torch.testing.assert_close(model(x, text, null, t, 4), model(x, torch.randn_like(text), null, t, 4))


def test_final_velocity_loss_uses_original_iid_timesteps():
    model = small_model()
    x, text, mask, _ = inputs()
    cfg = SimpleNamespace(
        label_drop_rate=0.1,
        t_logit_std=0.8,
        t_logit_mean=-0.8,
        noise_scale=2.0,
        depth_mode="adaptive",
        average_depth=8,
    )
    plan = DepthSchedule()
    torch.manual_seed(29)
    drop = torch.rand(len(x)) < 0.1
    t = torch.sigmoid(torch.randn(len(x)) * 0.8 - 0.8).clamp(1e-5, 1 - 1e-5)
    noise = torch.randn_like(x) * 2
    mask2 = torch.where(drop[:, None], torch.zeros_like(mask), mask)
    tb = t[:, None, None, None]
    xt = tb * x + (1 - tb) * noise
    pred = model(xt, text, mask2, t, plan.route(t))
    expected = ((pred - x) / (1 - tb).clamp_min(0.05)).square().mean()
    torch.manual_seed(29)
    actual, details = training_loss(model, x, text, mask, cfg, plan)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(t, details["timesteps"])
    assert details["depths"] == plan.route(t)


def test_sampler_keeps_cfg_depth_equal_and_exact_budget():
    class Dummy(torch.nn.Module):
        max_recursion_steps = 36

        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, x, text, mask, t, depth):
            self.calls.append((depth, t.clone(), mask.clone()))
            return torch.zeros_like(x)

    model = Dummy()
    cfg = SimpleNamespace(average_depth=8, depth_mode="adaptive", image_size=16, noise_scale=2.0)
    _, text, mask, _ = inputs(2)
    euler_sample(model, text, mask, cfg, steps=50, cfg_scale=6, initial_noise=torch.ones(2, 3, 16, 16))
    assert len(model.calls) == 100
    assert [c[0] for c in model.calls[::2]] == linear_depths(8, 50)
    assert sum(c[0] for c in model.calls[::2]) == 400
    for a, b in zip(model.calls[::2], model.calls[1::2]):
        assert a[0] == b[0]
        torch.testing.assert_close(a[1], b[1])
        assert not b[2].any()


def test_timestep_and_recursion_conditioning_both_active():
    model = small_model()
    x, text, mask, t = inputs()
    assert not torch.allclose(model(x, text, mask, t, 4), model(x, text, mask, 1 - t, 4))
    assert not torch.allclose(model(x, text, mask, t, 4), model(x, text, mask, t, 8))


def test_shared_stack_order_and_gradients():
    model = small_model(num_blocks=3)
    calls = []
    blocks = [model.block, *model.extra_blocks]
    for block in blocks:
        block.register_forward_pre_hook(lambda module, args: calls.append((module, len(args[0]))))
    output = model(*inputs(2), (1, 5))
    assert calls == [(block, n) for n in [2, 1, 1, 1, 1] for block in blocks]
    output.square().mean().backward()
    for block in blocks:
        assert block.img_qkv.weight.grad.abs().sum() > 0


def test_arbitrary_depth_and_single_step():
    from t2i.recursive.config import RecursiveConfig

    cfg = RecursiveConfig()
    cfg.configure(num_blocks=4, recursion_steps=41)
    assert cfg.model_kwargs()["num_blocks"] == 4
    assert cfg.schedule(7).depths.tolist() == [41] * 7
    assert cfg.max_recursion_steps >= 41
    cfg.configure(recursion_steps=37, depth_mode="adaptive")
    assert cfg.max_recursion_steps >= 55
    assert cfg.schedule(1).depths.tolist() == [37]
    assert sum(cfg.schedule(13).depths) == 37 * 13
    for overrides in [dict(num_blocks=0), dict(recursion_steps=0), dict(depth_span=37)]:
        with pytest.raises(ValueError):
            RecursiveConfig().configure(**overrides)
    with pytest.raises(ValueError):
        linear_depths(3, 0)
