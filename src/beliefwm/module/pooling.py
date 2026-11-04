"""From post beliefs to one belief per user.

A window's posts are not a sample of its people: a few prolific accounts write a
large share of them. Every user active in a window is therefore collapsed to one
point -- the mean belief of their posts in that window -- before the crowd is
treated as a cloud.
"""

from __future__ import annotations

import torch
from torch import Tensor


def user_means(beliefs: Tensor, post_user: Tensor, num_users: int) -> Tensor:
    """Average post beliefs into one belief per user slot.

    Args:
        beliefs: ``(P, d)`` post beliefs.
        post_user: ``(P,)`` user slot of each post, in ``[0, num_users)``.
        num_users: Number of user slots; a slot with no posts gets zeros.

    Returns:
        ``(num_users, d)`` mean belief per user.
    """
    sums = beliefs.new_zeros((num_users, beliefs.shape[1]))
    sums.index_add_(0, post_user, beliefs)
    counts = torch.bincount(post_user, minlength=num_users).clamp(min=1)
    return sums / counts.unsqueeze(1).to(beliefs.dtype)


def window_states(users: Tensor, user_window: Tensor, num_windows: int) -> Tensor:
    """Each window's crowd state: per-dimension mean and variance of its users' beliefs.

    Args:
        users: ``(U, d)`` one belief per user slot.
        user_window: ``(U,)`` window slot of each user, in ``[0, num_windows)``.
        num_windows: Number of windows.

    Returns:
        ``(num_windows, 2d)`` means, then variances (clamped at zero).
    """
    dims = int(users.shape[1])
    counts = torch.bincount(user_window, minlength=num_windows).clamp(min=1)
    scale = counts.to(users.dtype).unsqueeze(1)
    sums = users.new_zeros((num_windows, dims))
    sums.index_add_(0, user_window, users)
    means = sums / scale
    squares = users.new_zeros((num_windows, dims))
    squares.index_add_(0, user_window, users**2)
    variances = (squares / scale - means**2).clamp(min=0.0)
    return torch.cat([means, variances], dim=1)
