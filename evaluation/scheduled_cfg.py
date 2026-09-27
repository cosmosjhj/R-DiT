"""Attach known depths to the unchanged fixed-grid Euler/official CFG calls."""
from models.official_lightningdit import LightningDiT


class ScheduledEulerCFG:
    def __init__(self, model, schedule, time_grid):
        self.model = model
        self.depths = schedule.depths_for_timesteps(time_grid[:-1]).tolist()
        self.reset()

    def reset(self):
        self.calls = 0
        self.depth = None

    def forward(self, x, t, y):
        return self.model(x, t, y, recursion_steps=self.depth)

    def __call__(self, x, t, **kwargs):
        if self.calls >= len(self.depths):
            raise RuntimeError('More model evaluations than the configured Euler grid')
        self.depth = self.depths[self.calls]
        self.calls += 1
        return LightningDiT.forward_with_cfg(self, x, t, **kwargs)

    def check_complete(self):
        if self.calls != len(self.depths):
            raise RuntimeError('Euler model evaluation count differs from the configured grid')
