"""Full-batch recursion phases with the original sigmoid(N(0, 1)) marginal."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, ndtri
import torch


@dataclass(frozen=True)
class RecursionSchedule:
    # Equal-probability phases, ordered noise -> data in flow time.
    depths: tuple = (2, 4, 4, 6)

    def __post_init__(self):
        if not self.depths or any(type(k) is not int or k < 1 for k in self.depths):
            raise ValueError("Recursion depths must be positive integers")

    @classmethod
    def parse(cls, value):
        return cls(tuple(int(k) for k in value.split(",")))

    @property
    def boundaries(self):
        # Round once to the same FP32 representation used by training and ODE time.
        q = np.arange(1, len(self.depths), dtype=np.float64) / len(self.depths)
        return expit(ndtri(q)).astype(np.float32)

    @property
    def average_depth(self):
        return sum(self.depths) / len(self.depths)

    def phase_for_step(self, step):
        if step < 1:
            raise ValueError("Optimizer steps are one-indexed")
        return (step - 1) % len(self.depths)

    def sample_timesteps(self, phase, count, rng=None):
        if not 0 <= phase < len(self.depths):
            raise ValueError("Invalid recursion phase")
        rng = np.random if rng is None else rng
        q = (phase + rng.random(count)) / len(self.depths)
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
                    phase_probabilities=[1 / len(self.depths)] * len(self.depths),
                    average_training_depth=self.average_depth,
                    time_convention="flow t=0 noise, t=1 data; noise time=1-flow time",
                    timestep_distribution="sigmoid(N(0,1))",
                    phase_selection="(optimizer_step-1) % number_of_phases",
                    supervision="final recursion only")
