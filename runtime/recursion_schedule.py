"""Recursion regions calibrated to the actual Euler calls, not training quantiles."""
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.special import expit, logit, ndtr, ndtri
import torch


@lru_cache(maxsize=32)
def allocate_calls(depths, calls, target=4):
    """Find positive region counts closest to quarters at the target block budget."""
    if len(depths) != 4 or calls < 4:
        raise ValueError('Calibration requires four nonempty regions')
    desired = target * calls
    for distance in range(max(depths) * calls + 1):
        totals = [desired] if distance == 0 else [desired - distance, desired + distance]
        for total in totals:
            best = None
            for n0 in range(1, calls - 2):
                for n1 in range(1, calls - n0 - 1):
                    remaining = calls - n0 - n1
                    numerator = total - depths[0] * n0 - depths[1] * n1 - depths[3] * remaining
                    denominator = depths[2] - depths[3]
                    if denominator:
                        if numerator % denominator:
                            continue
                        choices = (numerator // denominator,)
                    elif numerator == 0:
                        choices = (remaining // 2, (remaining + 1) // 2)
                    else:
                        continue
                    for n2 in choices:
                        n3 = remaining - n2
                        if min(n2, n3) < 1:
                            continue
                        counts = (n0, n1, n2, n3)
                        score = (sum((4 * n - calls) ** 2 for n in counts), counts)
                        if best is None or score < best[0]:
                            best = (score, counts)
            if best is not None:
                return best[1]
    raise ValueError('No feasible positive region allocation')


@lru_cache(maxsize=8)
def euler_grid(num_time_points, timestep_shift):
    from transport import Sampler, create_transport
    transport = create_transport('Linear', 'velocity', None, None, None,
                                 use_cosine_loss=True, use_lognorm=True)
    sampler = Sampler(transport).sample_ode(
        sampling_method='euler', num_steps=num_time_points, atol=1e-6, rtol=1e-3,
        reverse=False, timestep_shift=timestep_shift)
    return sampler.__self__.t.numpy().copy()


@dataclass(frozen=True)
class RecursionSchedule:
    depths: tuple = (2, 4, 4, 6)
    num_time_points: int = 250
    timestep_shift: float = 0.3
    phase_seed: int = 20260913

    def __post_init__(self):
        if (len(self.depths) != 4 or any(type(k) is not int or k < 1 for k in self.depths)
                or sum(self.depths) != 16 or self.num_time_points < 5 or self.timestep_shift <= 0):
            raise ValueError('Expected four positive depths summing to 16 and a positive shifted Euler grid')

    @classmethod
    def parse(cls, value, num_time_points=250):
        return cls(tuple(int(k) for k in value.split(',')), num_time_points=num_time_points)

    @classmethod
    def from_dict(cls, value):
        result = cls(tuple(value['depths']), num_time_points=value['num_time_points'],
                     timestep_shift=value['timestep_shift'], phase_seed=value['phase_seed'])
        if result.as_dict() != value:
            raise ValueError('Saved schedule differs from the calibrated implementation')
        return result

    @cached_property
    def phase_call_counts(self):
        return allocate_calls(self.depths, self.num_time_points - 1)

    @cached_property
    def boundaries(self):
        grid = euler_grid(self.num_time_points, self.timestep_shift)
        cuts = np.cumsum(self.phase_call_counts)[:-1]
        return ((grid[cuts - 1].astype(np.float64) + grid[cuts]) / 2).astype(np.float32)

    @cached_property
    def quantile_edges(self):
        return np.concatenate(([0.], ndtr(logit(self.boundaries.astype(np.float64))), [1.]))

    @property
    def phase_probabilities(self):
        return np.diff(self.quantile_edges)

    @property
    def average_depth(self):
        return float(np.dot(self.phase_probabilities, self.depths))

    @property
    def average_sampling_depth(self):
        return sum(n * k for n, k in zip(self.phase_call_counts, self.depths)) / (self.num_time_points - 1)

    def phase_for_microbatch(self, step, micro, accumulation):
        if step < 1 or accumulation < 1 or not 0 <= micro < accumulation:
            raise ValueError('Expected one-indexed step and zero-indexed accumulation microbatch')
        counter = (step - 1) * accumulation + micro + 1
        # Counter-based CPU RNG keeps phase choice identical on all ranks and on resume.
        value = int(np.random.Philox(seed=self.phase_seed, counter=counter).random_raw())
        uniform = (value >> 11) * (1.0 / (1 << 53))
        return int(np.searchsorted(self.quantile_edges[1:-1], uniform, side='right'))

    def sample_timesteps(self, phase, count, rng=None):
        if not 0 <= phase < 4:
            raise ValueError("Invalid recursion phase")
        rng = np.random if rng is None else rng
        q = self.quantile_edges[phase] + rng.random(count) * self.phase_probabilities[phase]
        q = np.clip(q, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        t = expit(ndtri(q)).astype(np.float32)
        # Rounding at a quantile boundary must not assign a sample to another phase.
        edges = np.concatenate(([np.float32(0)], self.boundaries, [np.float32(1)]))
        t = np.clip(t, edges[phase], np.nextafter(np.float32(edges[phase + 1]), np.float32(0)))
        return torch.from_numpy(t)

    def depths_for_timesteps(self, timesteps):
        if torch.is_tensor(timesteps):
            if timesteps.device.type != "cpu":
                raise ValueError("Route known CPU timesteps before entering the GPU recursion loop")
            timesteps = timesteps.numpy()
        t = np.asarray(timesteps, dtype=np.float32)
        if not np.isfinite(t).all() or np.any((t < 0) | (t > 1)):
            raise ValueError("Flow timesteps must be finite and in [0, 1]")
        phases = np.searchsorted(self.boundaries, t, side="right")
        return np.asarray(self.depths)[phases]

    def as_dict(self):
        return dict(depths=list(self.depths), flow_boundaries=self.boundaries.tolist(),
                    phase_probabilities=self.phase_probabilities.tolist(),
                    average_training_depth=self.average_depth,
                    average_sampling_depth=self.average_sampling_depth,
                    sampling_phase_call_counts=list(self.phase_call_counts),
                    target_sampling_depth=4, num_time_points=self.num_time_points,
                    timestep_shift=self.timestep_shift, phase_seed=self.phase_seed,
                    calibration='closest-to-equal call counts at target recursion budget; '
                                'nearest lower budget if exact integer allocation is impossible',
                    time_convention="flow t=0 noise, t=1 data; noise time=1-flow time",
                    timestep_distribution="sigmoid(N(0,1))",
                    phase_selection='Philox counter=(optimizer_step-1)*accumulation+microbatch_index+1, '
                                    'weighted by original logit-normal region mass; shared across ranks',
                    supervision="final recursion only")
