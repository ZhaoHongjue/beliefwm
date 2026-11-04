"""The mass loss: error of the predicted change in the number of active users."""

from __future__ import annotations

from torch import Tensor


def log_volume_error(predicted: Tensor, target: Tensor) -> Tensor:
    """Mean squared error of the predicted change of log active users.

    Args:
        predicted: ``(B,)`` predicted ``log N_target - log N_source``.
        target: ``(B,)`` the observed change.
    """
    return ((predicted - target) ** 2).mean()
