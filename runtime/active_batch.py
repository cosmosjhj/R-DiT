"""CPU routing metadata; the GPU recursion loop never extracts scalar tensors."""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class RecursionPlan:
    order: torch.Tensor
    inverse: torch.Tensor
    active_counts: tuple
    depth_counts: tuple

    @classmethod
    def from_depths(cls, depths, capacity=6):
        if torch.is_tensor(depths):
            if depths.device.type != "cpu":
                raise ValueError("Routing must be prepared on CPU")
            depths = depths.numpy()
        depths = np.asarray(depths)
        if (
            depths.ndim != 1
            or depths.size == 0
            or depths.dtype.kind not in "iu"
            or np.any((depths < 1) | (depths > capacity))
        ):
            raise ValueError("Expected a nonempty integer depth vector in [1, capacity]")
        order = np.argsort(-depths.astype(np.int64), kind="stable")
        return cls(
            torch.from_numpy(order.copy()),
            torch.from_numpy(np.argsort(order)),
            tuple(int(np.count_nonzero(depths >= k)) for k in range(1, int(depths.max()) + 1)),
            tuple(int(np.count_nonzero(depths == k)) for k in range(1, capacity + 1)),
        )
