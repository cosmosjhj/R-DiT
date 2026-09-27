"""Validate exact R4 work on the byte-identical original VA-VAE Euler grid."""
import hashlib
import numpy as np
import torch
from recursion_schedule import euler_grid
from scheduled_cfg import ScheduledEulerCFG


def build_depth_plan(training_schedule, time_grid):
    if torch.is_tensor(time_grid):
        if time_grid.device.type != 'cpu':
            raise ValueError('Expected the original CPU grid')
        time_grid = time_grid.numpy()
    grid = np.asarray(time_grid)
    original = euler_grid(50, .3)
    if grid.dtype != original.dtype or not np.array_equal(grid, original):
        raise ValueError('The original 50-point VA-VAE Euler grid must remain unchanged')
    depths = training_schedule.depths_for_timesteps(grid[:-1])
    if not np.array_equal(depths, training_schedule.inference_depths) or depths.sum() != 196:
        raise ValueError('Inference must use the training schedule and exactly 196 passes')
    return dict(mode='exact_R4_linear_progress_2to6', num_time_points=50,
        euler_model_calls=49, average_sampling_depth=4., total_recursions=196,
        fixed_r4_total_recursions=196, timestep_shift=.3,
        grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(), time_grid=grid.tolist(),
        depths_per_euler_evaluation=depths.tolist(),
        training_boundaries=training_schedule.boundaries.tolist(), inference_adjustments=[])


class MatchedEulerCFG(ScheduledEulerCFG):
    def __init__(self, model, training_schedule, time_grid):
        self.plan = build_depth_plan(training_schedule, time_grid)
        super().__init__(model, training_schedule, time_grid)
