"""Fixed and adaptive pass budgets on shifted Euler grids."""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.special import logit, ndtr
import torch


@lru_cache(maxsize=8)
def euler_grid(num_time_points, timestep_shift):
    from transport import Sampler, create_transport

    transport = create_transport(
        "Linear", "velocity", None, None, None, use_cosine_loss=True, use_lognorm=True
    )
    sampler = Sampler(transport).sample_ode(
        sampling_method="euler",
        num_steps=num_time_points,
        atol=1e-6,
        rtol=1e-3,
        reverse=False,
        timestep_shift=timestep_shift,
    )
    return sampler.__self__.t.numpy().copy()


def linear_depths(calls, average=4, span=None):
    """Round a symmetric ramp while retaining exactly calls * average passes."""
    if type(calls) is not int or calls < 1 or type(average) is not int or average < 1:
        raise ValueError("T and R must be positive integers")
    if span is None:
        span = average // 2
    if type(span) is not int or not 0 <= span < average:
        raise ValueError("Depth span must be an integer from zero to R - 1")
    if calls == 1 or span == 0:
        return np.full(calls, average, dtype=np.int64)
    j = np.arange(calls, dtype=np.int64)
    denominator = calls - 1
    numerator = (average - span) * denominator + 2 * span * j
    depths, remainders = np.divmod(numerator, denominator)
    deficit = int(average * calls - depths.sum())
    order = np.lexsort((j, -remainders))
    depths[order[:deficit]] += 1
    return depths


def add_depth_arguments(parser):
    parser.add_argument(
        "--R",
        "--recursion-steps",
        type=int,
        dest="recursion_steps",
        help="Passes per prediction (mean for adaptive mode)",
    )
    parser.add_argument("--depth-mode", choices=("fixed", "adaptive"))
    parser.add_argument("--depth-span", type=int, help="Adaptive ramp from R - span to R + span")


def schedule_from_args(args, num_time_points=50):
    average = 4 if args.recursion_steps is None else args.recursion_steps
    mode = args.depth_mode or ("adaptive" if args.recursion_steps is None else "fixed")
    if mode == "fixed" and args.depth_span not in (None, 0):
        raise ValueError("A depth span requires adaptive mode")
    return RecursionSchedule(
        num_time_points=num_time_points, average=average, span=0 if mode == "fixed" else args.depth_span
    )


@dataclass(frozen=True)
class RecursionSchedule:
    num_time_points: int = 50
    timestep_shift: float = 0.3
    average: int = 4
    span: int | None = None

    def __post_init__(self):
        if self.timestep_shift != 0.3:
            raise ValueError("This sampler uses a timestep shift of 0.3")
        depths = linear_depths(self.num_time_points - 1, self.average, self.span)
        object.__setattr__(self, "span", int(depths[-1]) - self.average)

    @cached_property
    def inference_depths(self):
        return linear_depths(self.num_time_points - 1, self.average, self.span)

    @cached_property
    def depths(self):
        # A short grid can skip intermediate integers on a wide ramp.
        return tuple(int(k) for k in np.unique(self.inference_depths))

    @cached_property
    def boundaries(self):
        grid = euler_grid(self.num_time_points, self.timestep_shift)
        cuts = np.flatnonzero(np.diff(self.inference_depths)) + 1
        return ((grid[cuts - 1].astype(np.float64) + grid[cuts]) / 2).astype(np.float32)

    @property
    def probabilities(self):
        edges = np.concatenate(([0.0], ndtr(logit(self.boundaries.astype(np.float64))), [1.0]))
        return np.diff(edges)

    @property
    def average_depth(self):
        return float(np.dot(self.probabilities, self.depths))

    def depths_for_timesteps(self, timesteps):
        if torch.is_tensor(timesteps):
            if timesteps.device.type != "cpu":
                raise ValueError("Build the depth plan from CPU timesteps before the GPU forward")
            timesteps = timesteps.numpy()
        times = np.asarray(timesteps, dtype=np.float32)
        if not np.isfinite(times).all() or np.any((times < 0) | (times > 1)):
            raise ValueError("Flow timesteps must be finite and in [0, 1]")
        return np.asarray(self.depths)[np.searchsorted(self.boundaries, times, side="right")]

    def as_dict(self):
        return dict(
            depths=list(self.depths),
            num_time_points=self.num_time_points,
            timestep_shift=self.timestep_shift,
            flow_boundaries=self.boundaries.tolist(),
            depth_probabilities=self.probabilities.tolist(),
            average_training_depth=self.average_depth,
            average_sampling_depth=float(self.average),
            inference_depths=self.inference_depths.tolist(),
            sampling_depth_counts=[int((self.inference_depths == k).sum()) for k in self.depths],
            calibration=f"linear {self.average - self.span} to {self.average + self.span} across Euler evaluation indices; largest-remainder rounding; "
            "training transitions at midpoints of adjacent original shifted grid calls",
            time_convention="flow s=0 noise, s=1 data; user noise time t=1-s",
            timestep_distribution="independent sigmoid(N(0,1)) per example and rank",
            supervision="final assigned recursion only; full backpropagation",
        )

    @classmethod
    def from_dict(cls, value):
        depths = value["depths"]
        if not depths:
            raise ValueError("Missing checkpoint recursion depths")
        result = cls(
            num_time_points=value["num_time_points"],
            timestep_shift=value["timestep_shift"],
            average=int(value["average_sampling_depth"]),
            span=(depths[-1] - depths[0]) // 2,
        )
        if result.as_dict() != value:
            raise ValueError("Checkpoint schedule differs from this pinned implementation")
        return result


def main():
    """Show the released sampling schedule without loading data or model weights."""
    from itertools import groupby

    import argparse

    parser = argparse.ArgumentParser()
    add_depth_arguments(parser)
    parser.add_argument("--T", type=int, default=49, help="Number of Euler updates")
    args = parser.parse_args()
    schedule = schedule_from_args(args, args.T + 1)
    grid = euler_grid(schedule.num_time_points, schedule.timestep_shift)
    depths = schedule.depths_for_timesteps(grid[:-1])
    print("Euler predictions     Passes per prediction")
    start = 1
    for depth, group in groupby(depths):
        end = start + len(list(group)) - 1
        interval = f"{start}-{end}"
        print(f"{interval:<22}{depth}")
        start = end + 1
    print(
        f"{len(depths)} predictions, {depths.sum()} passes per guidance branch "
        f"({depths.mean():g} passes on average)."
    )


if __name__ == "__main__":
    main()
