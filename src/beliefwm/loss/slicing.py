"""Random projection directions, shared by the sliced losses.

A sliced distance compares two point clouds in many dimensions by projecting
both onto random lines and comparing the one-dimensional results, where
comparing distributions is just sorting.
"""

from __future__ import annotations

import torch
from torch import Tensor


def unit_directions(
    dims: int, count: int, generator: torch.Generator, device: torch.device | str = "cpu"
) -> Tensor:
    """``(count, dims)`` random directions of unit length.

    Drawn on the CPU from ``generator``, so a seed gives the same directions on
    any device, then moved to ``device``.
    """
    directions = torch.randn((count, dims), generator=generator)
    directions = directions / directions.norm(p=2, dim=1, keepdim=True)
    moved: Tensor = directions.to(device)
    return moved
