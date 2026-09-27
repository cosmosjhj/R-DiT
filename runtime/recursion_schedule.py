"""A discrete linear progress ramp calibrated to the unchanged 50-point sampler."""
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.special import logit, ndtr
import torch


@lru_cache(maxsize=8)
def euler_grid(num_time_points, timestep_shift):
    from transport import Sampler, create_transport
    transport = create_transport('Linear', 'velocity', None, None, None,
                                 use_cosine_loss=True, use_lognorm=True)
    sampler = Sampler(transport).sample_ode(
        sampling_method='euler', num_steps=num_time_points, atol=1e-6, rtol=1e-3,
        reverse=False, timestep_shift=timestep_shift)
    return sampler.__self__.t.numpy().copy()


def linear_depths(calls):
    if calls < 5:
        raise ValueError('At least five model calls are required')
    j = np.arange(calls, dtype=np.int64)
    numerator = 2 * (calls - 1) + 4 * j
    denominator = calls - 1
    depths, remainders = np.divmod(numerator, denominator)
    deficit = int(4 * calls - depths.sum())
    order = np.lexsort((j, -remainders))
    depths[order[:deficit]] += 1
    assert depths.sum() == 4 * calls and depths[0] == 2 and depths[-1] == 6
    return depths


@dataclass(frozen=True)
class RecursionSchedule:
    num_time_points: int = 50
    timestep_shift: float = .3
    depths: tuple = (2, 3, 4, 5, 6)

    def __post_init__(self):
        if (self.num_time_points != 50 or self.timestep_shift != .3
                or self.depths != (2, 3, 4, 5, 6)):
            raise ValueError('This experiment is calibrated to the original shifted T=50 grid')

    @cached_property
    def inference_depths(self):
        return linear_depths(self.num_time_points - 1)

    @cached_property
    def boundaries(self):
        grid = euler_grid(self.num_time_points, self.timestep_shift)
        cuts = np.flatnonzero(np.diff(self.inference_depths)) + 1
        return ((grid[cuts - 1].astype(np.float64) + grid[cuts]) / 2).astype(np.float32)

    @property
    def probabilities(self):
        edges = np.concatenate(([0.], ndtr(logit(self.boundaries.astype(np.float64))), [1.]))
        return np.diff(edges)

    @property
    def average_depth(self):
        return float(np.dot(self.probabilities, self.depths))

    def depths_for_timesteps(self, timesteps):
        if torch.is_tensor(timesteps):
            if timesteps.device.type != 'cpu':
                raise ValueError('Build the depth plan from CPU timesteps before the GPU forward')
            timesteps = timesteps.numpy()
        times = np.asarray(timesteps, dtype=np.float32)
        if not np.isfinite(times).all() or np.any((times < 0) | (times > 1)):
            raise ValueError('Flow timesteps must be finite and in [0, 1]')
        return np.asarray(self.depths)[np.searchsorted(self.boundaries, times, side='right')]

    def as_dict(self):
        return dict(depths=list(self.depths), num_time_points=self.num_time_points,
            timestep_shift=self.timestep_shift, flow_boundaries=self.boundaries.tolist(),
            depth_probabilities=self.probabilities.tolist(), average_training_depth=self.average_depth,
            average_sampling_depth=4., inference_depths=self.inference_depths.tolist(),
            sampling_depth_counts=[int((self.inference_depths == k).sum()) for k in self.depths],
            calibration='linear 2 to 6 across Euler evaluation indices; largest-remainder rounding; '
                        'training transitions at midpoints of adjacent original shifted grid calls',
            time_convention='flow s=0 noise, s=1 data; user noise time t=1-s',
            timestep_distribution='independent sigmoid(N(0,1)) per example and rank',
            supervision='final assigned recursion only; full backpropagation')

    @classmethod
    def from_dict(cls, value):
        result = cls(num_time_points=value['num_time_points'], timestep_shift=value['timestep_shift'])
        if result.as_dict() != value:
            raise ValueError('Checkpoint schedule differs from this pinned implementation')
        return result
