import torch as th


def mean_flat(x):
    """Average all non-batch dimensions."""
    return th.mean(x, dim=list(range(1, len(x.size()))))
