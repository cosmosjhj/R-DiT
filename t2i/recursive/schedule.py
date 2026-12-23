"""Fixed and adaptive pass budgets on the unchanged LDT noise-to-clean Euler grid."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import logit, ndtr


def linear_depths(average: int, calls: int, span: int | None = None) -> list[int]:
    if type(average) is not int or average < 1 or type(calls) is not int or calls < 1:
        raise ValueError("R and T must be positive integers")
    # A symmetric ramp preserves the mean. The original R8 recipe uses ±4.
    if span is None:
        span = average // 2
    if type(span) is not int or not 0 <= span < average:
        raise ValueError("Depth span must be a nonnegative integer smaller than the mean")
    if calls == 1 or span == 0:
        return [average] * calls
    j = np.arange(calls, dtype=np.int64)
    depths, remainders = np.divmod((average - span) * (calls - 1) + 2 * span * j, calls - 1)
    extra = int(average * calls - depths.sum())
    depths[np.lexsort((j, -remainders))[:extra]] += 1
    assert depths.sum() == average * calls and np.all(np.diff(depths) >= 0)
    return depths.tolist()


@dataclass(frozen=True)
class DepthSchedule:
    average: int = 8
    calls: int = 100
    logit_mean: float = -0.8
    logit_std: float = 0.8
    span: int | None = None

    def __post_init__(self):
        if self.logit_std <= 0:
            raise ValueError("Timestep standard deviation must be positive")
        linear_depths(self.average, self.calls, self.span)

    @property
    def grid(self):
        return torch.linspace(0, 1, self.calls + 1, dtype=torch.float32).numpy().astype(np.float64)

    @property
    def depths(self):
        return np.asarray(linear_depths(self.average, self.calls, self.span))

    @property
    def transitions(self):
        return np.flatnonzero(self.depths[1:] != self.depths[:-1]) + 1

    @property
    def boundaries(self):
        i = self.transitions
        return np.r_[0.0, (self.grid[i - 1] + self.grid[i]) / 2, 1.0]

    @property
    def bucket_depths(self):
        return self.depths[np.r_[0, self.transitions]]

    def route(self, timesteps: torch.Tensor) -> tuple[int, ...]:
        # Match the ImageNet IID-per-image router, including shrinking active batches.
        values = timesteps.detach().float().cpu().numpy()
        buckets = np.searchsorted(self.boundaries[1:-1], values, side="right")
        return tuple(int(x) for x in self.bucket_depths[buckets])

    def manifest(self):
        probabilities = np.diff(ndtr((logit(self.boundaries) - self.logit_mean) / self.logit_std))
        return {
            "average_inference_depth": self.average,
            "actual_model_calls": self.calls,
            "total_recursion_passes": int(self.depths.sum()),
            "depths": self.depths.tolist(),
            "model_call_timesteps": self.grid[:-1].tolist(),
            "boundaries": self.boundaries.tolist(),
            "bucket_depths": self.bucket_depths.tolist(),
            "probabilities": probabilities.tolist(),
            "expected_training_depth": float(probabilities @ self.bucket_depths),
            "timestep_distribution": f"sigmoid(N({self.logit_mean}, {self.logit_std}^2))",
            "direction": "noise to clean; increasing t",
            "timestep_shift": None,
            "training_sampling": "IID per image, sampled before routing",
            "stratification": False,
            "importance_weights": False,
            "learned_router": False,
            "rounding": "floor; largest remainder; earlier call wins equal remainder",
        }
