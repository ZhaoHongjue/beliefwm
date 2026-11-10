"""The reweighting predictor: who of today's crowd shows up tomorrow, and how many.

About 94% of a window's users were not active in the previous one, so moving
today's users one by one is the wrong picture. What carries over is the *kinds*
of people: behind the forum stands a population, and each day its members post
or not depending on who they are and on the day. Today's users are that
population thinned by today's activity, tomorrow's by tomorrow's, so tomorrow's
crowd is today's reweighted by the ratio of the two days' activity:

    log weight_i = f(x_i, day t+1) - f(x_i, day t) - k (log N_t - mean log N)

with ``f(x, day)`` one small network, how active a user of belief ``x`` is on a
day described by its calendar phase and (optionally) its news. The last term is
the forum's own pull back to its usual size: a crowd larger than the days explain
shrinks. The weights are not normalised: their sum is the predicted number of
users tomorrow, their proportions the predicted composition.

``f`` sees one user and one day, never the crowd, so it cannot tell the training
days apart; and where the two days look alike every weight is the same, so the
composition stays today's. With ``f`` the same for every user and linear in the
news mass this is the closed-form volume head of :mod:`beliefwm.news.volume`
(calendar, surge of mass, reversion). ``f`` starts at zero and ``k`` at zero, so
an untrained predictor says "tomorrow is today": every weight is one.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from beliefwm.news.volume import CALENDAR_WIDTH


@dataclass(frozen=True, slots=True)
class ReweightingConfig:
    """Size of the activity network and the news it reads.

    Attributes:
        hidden: Width of the network's hidden layer.
        news_dim: Width of one day's news; 0 reads no news. The action of a
            transition holds both days', ``2 * news_dim`` values.
    """

    hidden: int = 64
    news_dim: int = 0


class ReweightingPredictor(nn.Module):
    """Each user's weight tomorrow: the ratio of the two days' activity, and the pull back.

    Args:
        belief_dim: Dimensions of a belief point.
        config: Network size and news width.
    """

    # Registered buffer, annotated so it types as a tensor.
    volume_center: Tensor

    def __init__(self, belief_dim: int, config: ReweightingConfig | None = None) -> None:
        super().__init__()
        self.config = config or ReweightingConfig()
        self.belief_dim = belief_dim
        width = belief_dim + CALENDAR_WIDTH + self.config.news_dim
        self.activity = nn.Sequential(
            nn.Linear(width, self.config.hidden),
            nn.SiLU(),
            # No bias: a constant activity cancels in the ratio of two days.
            nn.Linear(self.config.hidden, 1, bias=False),
        )
        last = self.activity[-1]
        if not isinstance(last, nn.Linear):
            raise TypeError("the network must end in a linear layer")
        nn.init.zeros_(last.weight)
        self.reversion = nn.Parameter(torch.zeros(()))
        self.register_buffer("volume_center", torch.zeros(()))

    @property
    def action_dim(self) -> int:
        """Width of a transition's action: both days' news."""
        return 2 * self.config.news_dim

    def set_center(self, mean_log_users: float) -> None:
        """Centre the log-users input on the training windows' mean."""
        self.volume_center.fill_(mean_log_users)

    def log_activity(self, points: Tensor, phase: Tensor, news: Tensor | None) -> Tensor:
        """``(U,)`` ``f``: how active each user's kind is on the day given per user.

        Args:
            points: ``(U, d)`` users.
            phase: ``(U, 4)`` the day's calendar phase, per user.
            news: ``(U, news_dim)`` the day's news, per user; ``None`` without news.
        """
        parts = [points, phase] if news is None else [points, phase, news]
        activity: Tensor = self.activity(torch.cat(parts, dim=1)).squeeze(1)
        return activity

    def forward(
        self,
        points: Tensor,
        user_window: Tensor,
        log_users: Tensor,
        phase: Tensor,
        next_phase: Tensor,
        action: Tensor | None = None,
    ) -> Tensor:
        """``(U,)`` each user's log weight tomorrow.

        Args:
            points: ``(U, d)`` today's users, grouped by window.
            user_window: ``(U,)`` window slot of each user, in ``[0, B)``.
            log_users: ``(B,)`` each window's log active users.
            phase: ``(B, 4)`` each window's calendar phase.
            next_phase: ``(B, 4)`` each next window's calendar phase.
            action: ``(B, 2 * news_dim)`` each window's news, then the next
                window's; both days quiet (zeros) when omitted.

        Raises:
            ValueError: If an action is given to a predictor that reads none.
        """
        width = self.config.news_dim
        today: Tensor | None = None
        tomorrow: Tensor | None = None
        if width:
            if action is None:
                action = phase.new_zeros(phase.shape[0], 2 * width)
            today, tomorrow = action[:, :width][user_window], action[:, width:][user_window]
        elif action is not None:
            raise ValueError("this predictor reads no action")
        change = self.log_activity(points, next_phase[user_window], tomorrow) - self.log_activity(
            points, phase[user_window], today
        )
        pull = self.reversion * (log_users - self.volume_center)
        return change - pull[user_window]
