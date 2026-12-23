"""Route each Euler evaluation to its scheduled recursion depth."""

import torch


class ScheduledEulerCFG:
    def __init__(self, model, depths):
        self.model = model
        self.depths = depths
        self.reset()

    def reset(self):
        self.calls = 0
        self.depth = None

    def forward(self, x, t, y):
        return self.model(x, t, y, recursion_steps=self.depth)

    def __call__(self, x, t, **kwargs):
        if self.calls >= len(self.depths):
            raise RuntimeError("More model evaluations than the configured Euler grid")
        self.depth = self.depths[self.calls]
        self.calls += 1
        return self.forward_with_cfg(x, t, **kwargs)

    def check_complete(self):
        if self.calls != len(self.depths):
            raise RuntimeError("Euler model evaluation count differs from the configured grid")

    # LightningDiT (HUST Vision Lab), see licenses/LightningDiT-MIT.txt.
    def forward_with_cfg(self, x, t, y, cfg_scale, cfg_interval=None, cfg_interval_start=None):
        """Apply the ImageNet recipe's three-channel classifier-free guidance."""
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)

        if cfg_interval is True:
            timestep = t[0]
            if timestep < cfg_interval_start:
                half_eps = cond_eps

        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
