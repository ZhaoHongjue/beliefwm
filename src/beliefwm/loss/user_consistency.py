"""User consistency: one person's posts should sit together, different people apart.

Within one window, everyone posts about the same topic and the same events; what
tells people apart is their opinion and their style. The loss is a Fisher-style
ratio computed inside windows: how far posts sit from their author's mean,
divided by how far authors sit from their window's mean. Lowering it anchors the
directions that separate people -- the directions stance lives in -- which the
prediction and anti-collapse losses alone are indifferent to.

The only supervision is who wrote which post: no stance labels and no
reconstruction. It is the user-stance idea behind InfoVGAE, restated as a loss.
The ratio cannot run away by spreading users apart forever, because the
anti-collapse loss pins the scale of the beliefs.
"""

from __future__ import annotations

import torch
from torch import Tensor


def user_consistency(
    beliefs: Tensor,
    post_user: Tensor,
    user_beliefs: Tensor,
    user_window: Tensor,
    num_windows: int,
) -> Tensor:
    """Within-user over across-user spread of the beliefs, inside windows.

    The numerator pools the squared distances of posts from their author's mean
    over authors with at least two posts, divided by those authors' degrees of
    freedom (posts minus one). The denominator is the mean squared distance of
    author means from their window's mean.

    Args:
        beliefs: ``(P, d)`` post beliefs.
        post_user: ``(P,)`` user slot of each post.
        user_beliefs: ``(U, d)`` mean belief per user slot
            (:func:`beliefwm.module.pooling.user_means`).
        user_window: ``(U,)`` window slot of each user.
        num_windows: Number of window slots.

    Returns:
        The ratio; zero when no user wrote twice.
    """
    post_counts = torch.bincount(post_user, minlength=user_beliefs.shape[0])
    multi = post_counts >= 2
    if not bool(multi.any()):
        return beliefs.new_zeros(())
    deviations = ((beliefs - user_beliefs[post_user]) ** 2).sum(dim=1)
    within = deviations[multi[post_user]].sum() / (post_counts[multi] - 1).sum().clamp(min=1)

    window_sums = beliefs.new_zeros((num_windows, beliefs.shape[1]))
    window_sums.index_add_(0, user_window, user_beliefs)
    user_counts = torch.bincount(user_window, minlength=num_windows).clamp(min=1)
    window_means = window_sums / user_counts.unsqueeze(1)
    across = ((user_beliefs - window_means[user_window]) ** 2).sum(dim=1).mean()
    return within / (across + 1e-6)
