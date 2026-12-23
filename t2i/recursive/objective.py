"""One final-exit LDT velocity loss, IID times, and adaptive Euler inference."""

import torch

from .schedule import linear_depths


def training_loss(model, images, text, mask, cfg, schedule):
    b = len(images)
    drop = torch.rand(b, device=images.device) < cfg.label_drop_rate
    mask = torch.where(drop[:, None], torch.zeros_like(mask), mask)
    t = torch.sigmoid(torch.randn(b, device=images.device) * cfg.t_logit_std + cfg.t_logit_mean).clamp(
        1e-5, 1 - 1e-5
    )
    noise = torch.randn_like(images) * cfg.noise_scale
    tb = t[:, None, None, None]
    noisy = images * tb + noise * (1 - tb)
    depths = schedule.route(t) if cfg.depth_mode == "adaptive" else (cfg.average_depth,) * b
    pred = model(noisy, text, mask, t, depths)
    scale = (1 - tb).clamp_min(0.05)
    target = (images - noisy) / scale
    loss = ((pred - noisy) / scale - target).square().mean()
    return loss, {"depths": depths, "timesteps": t.detach(), "dropped_prompts": drop.detach()}


@torch.no_grad()
def euler_sample(model, text, mask, cfg, steps=100, cfg_scale=6.0, initial_noise=None):
    was_training = model.training
    model.eval()
    span = getattr(cfg, "depth_span", None) if cfg.depth_mode == "adaptive" else 0
    depths = linear_depths(cfg.average_depth, steps, span)
    if max(depths) > model.max_recursion_steps:
        raise ValueError("Inference schedule exceeds trained embedding capacity")
    x = (
        initial_noise.clone()
        if initial_noise is not None
        else torch.randn(
            len(text), 3, cfg.image_size, cfg.image_size, device=text.device, dtype=text.dtype
        )
        * cfg.noise_scale
    )
    grid = torch.linspace(0, 1, steps + 1, device=x.device)
    null_mask = torch.zeros_like(mask)
    for i, depth in enumerate(depths):
        t = torch.full((len(x),), float(grid[i]), device=x.device)
        with torch.autocast(
            "cuda", dtype=text.dtype, enabled=x.is_cuda and text.dtype in (torch.bfloat16, torch.float16)
        ):
            pred = model(x, text, mask, t, depth)
            if cfg_scale != 1:
                uncond = model(x, text, null_mask, t, depth)
                pred = uncond + cfg_scale * (pred - uncond)
        velocity = (pred - x) / (1 - t[:, None, None, None]).clamp_min(0.05)
        x = x + velocity * (grid[i + 1] - grid[i])
    model.train(was_training)
    return x.clamp(-1, 1)
