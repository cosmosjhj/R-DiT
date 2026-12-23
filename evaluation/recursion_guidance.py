"""ImageNet self-guidance from consecutive passes of the same EMA model."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class RecursionGuidance:
    """Use the previous conditional prediction at the same latent and flow time."""

    scale: float = 2.0
    start: float = 0.0
    end: float = 0.05

    def __post_init__(self):
        if not math.isfinite(self.scale) or self.scale < 0:
            raise ValueError("Self-guidance scale must be finite and nonnegative")
        if not 0 <= self.start < self.end <= 1:
            raise ValueError("Self-guidance requires 0 <= start < end <= 1")

    def active(self, time):
        return self.scale != 1 and self.start <= time < self.end

    def validate_schedule(self, grid, depths):
        if self.scale == 1:
            return
        active_depths = [d for t, d in zip(grid[:-1], depths) if self.active(t)]
        if not active_depths:
            raise ValueError("No Euler evaluation falls in the self-guidance interval")
        if min(active_depths) < 2:
            raise ValueError("Self-guidance requires at least two passes at every guided step")

    def __call__(
        self,
        model,
        x,
        t,
        depth,
        y,
        cfg_scale,
        cfg_interval=False,
        cfg_interval_start=0.11,
        flow_time=None,
    ):
        # The solver carries two copies. Skip the null-label branch outside the CFG interval.
        n = len(x) // 2
        z = x[:n]
        time = t[0] if flow_time is None else flow_time
        cfg_on = cfg_scale != 1 and (not cfg_interval or cfg_interval_start <= time < 1)
        sg_on = self.active(time)
        inputs = (torch.cat([z, z]), t, y) if cfg_on else (z, t[:n], y[:n])
        if sg_on:
            pred, previous = model(*inputs, recursion_steps=depth, return_previous=True)
        else:
            pred = model(*inputs, recursion_steps=depth)
        cond = pred[:n]
        guided = cond
        if cfg_on:
            uncond = pred[n:]
            guided = uncond + cfg_scale * (cond - uncond)
        if sg_on:
            # Both terms use conditional predictions, including when CFG is active.
            guided = guided + (self.scale - 1) * (cond - previous[:n])
        return torch.cat([guided, guided])
