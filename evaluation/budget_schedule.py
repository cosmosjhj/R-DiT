"""Verify the checkpoint recursion budget on the requested Euler grid."""

from dataclasses import replace
import hashlib
import numpy as np
import torch
from recursion_schedule import euler_grid
from scheduled_cfg import ScheduledEulerCFG


def build_depth_plan(training_schedule, time_grid):
    if torch.is_tensor(time_grid):
        if time_grid.device.type != "cpu":
            raise ValueError("Expected the original CPU grid")
        time_grid = time_grid.numpy()
    grid = np.asarray(time_grid)
    schedule = replace(training_schedule, num_time_points=len(grid))
    expected = euler_grid(schedule.num_time_points, schedule.timestep_shift)
    if grid.dtype != expected.dtype or not np.array_equal(grid, expected):
        raise ValueError("Expected the shifted Euler grid")
    depths = schedule.depths_for_timesteps(grid[:-1])
    total = schedule.average * len(depths)
    if not np.array_equal(depths, schedule.inference_depths) or depths.sum() != total:
        raise ValueError("Inference must preserve the checkpoint recursion budget")
    plan = dict(
        mode=f"exact_R{schedule.average}_linear_progress_{depths[0]}to{depths[-1]}",
        num_time_points=len(grid),
        euler_model_calls=len(depths),
        average_sampling_depth=float(schedule.average),
        total_recursions=total,
        timestep_shift=schedule.timestep_shift,
        grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
        time_grid=grid.tolist(),
        depths_per_euler_evaluation=depths.tolist(),
        training_boundaries=training_schedule.boundaries.tolist(),
        inference_adjustments=[],
    )
    if schedule.average == 4:  # Keep existing R4 sampling manifests resumable.
        plan["fixed_r4_total_recursions"] = total
    return plan


class MatchedEulerCFG(ScheduledEulerCFG):
    def __init__(self, model, training_schedule, time_grid, self_guidance=None):
        self.plan = build_depth_plan(training_schedule, time_grid)
        super().__init__(model, self.plan["depths_per_euler_evaluation"])
        self.guidance = self_guidance
        if self_guidance is not None:
            # Use the solver's CPU grid to avoid synchronizing CUDA for interval checks.
            self.times = torch.as_tensor(time_grid)
            self_guidance.validate_schedule(self.times, self.depths)

    def forward_with_cfg(self, x, t, **kwargs):
        if self.guidance is not None:
            return self.guidance(
                self.model, x, t, self.depth, flow_time=self.times[self.calls - 1], **kwargs
            )
        return super().forward_with_cfg(x, t, **kwargs)
