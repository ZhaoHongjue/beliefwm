"""The prototype predictor: a crowd as counts on a few learned kinds of people.

``K`` prototypes ``c_k`` are learned points in belief space. A user goes to every
prototype softly, the closer the more:

    a_ik = softmax_k(-|x_i - c_k|^2 / tau)

so today's count of kind ``k`` is ``n_k = sum_i a_ik`` and the counts add up to
the number of users. Every kind's count tomorrow is predicted from its own:

    log n_k(t+1) = log n_k(t) + f(c_k, log n_k(t), d_t, d_{t+1})

with ``d`` a day's calendar phase and (optionally) news, and ``f`` linear and
shared by every kind. ``f`` sees one kind at a time -- never the whole table of
counts nor any statistic of the crowd -- so it cannot tell the training days
apart; a negative weight on ``log n_k`` pulls a kind back to its usual size,
which is how the composition reverts. With ``interactions`` on, ``f`` also
holds ``c_k^T M [d_t, d_{t+1}]``: the days move each kind by its position, so a
news day or a weekday can bring more of one kind of people than of another,
not only more people. ``f`` starts at zero, so an untrained predictor says
"tomorrow is today".

The prototypes start on users drawn from the training windows
(:meth:`PrototypePredictor.set_prototypes`). ``tau`` is set so that a user goes
to ``cells_per_user`` prototypes on average, counted as the exponential of the
entropy of their assignment (:meth:`PrototypePredictor.fit_temperature`); the
trainer sets it again at the start of every epoch, so it follows the belief
space as the encoder and the prototypes move. In many dimensions a user's
nearest and second-nearest prototypes are almost as far, so ``tau`` has to be
set from the spread it gives, not from the distances themselves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn

from beliefwm.news.volume import CALENDAR_WIDTH

# Bisection steps on log tau; each halves the bracket (a factor of 1e12 to start).
TEMPERATURE_STEPS: Final = 50


@dataclass(frozen=True, slots=True)
class PrototypeConfig:
    """How many prototypes, and the news the predictor reads.

    Attributes:
        count: Number of prototypes ``K``.
        cells_per_user: How many prototypes a user goes to on average (the
            exponential of the entropy of their assignment), between 1 and
            ``count``; it sets the temperature.
        news_dim: Width of one day's news; 0 reads no news. The action of a
            transition holds both days', ``2 * news_dim`` values.
        interactions: Let the two days' calendar and news move each prototype
            by its position (``c_k^T M [d_t, d_{t+1}]``), not every one alike.
    """

    count: int = 32
    cells_per_user: float = 2.0
    news_dim: int = 0
    interactions: bool = False

    def __post_init__(self) -> None:
        if not 1.0 < self.cells_per_user < self.count:
            raise ValueError(
                f"cells_per_user must lie in (1, {self.count}), got {self.cells_per_user}"
            )


class PrototypePredictor(nn.Module):
    """Prototypes, the soft assignment to them, and the linear count equation.

    Args:
        belief_dim: Dimensions of a belief point.
        config: Number of prototypes and news width.
    """

    # Registered buffers, annotated so they type as tensors.
    temperature: Tensor
    count_center: Tensor

    def __init__(self, belief_dim: int, config: PrototypeConfig | None = None) -> None:
        super().__init__()
        self.config = config or PrototypeConfig()
        self.belief_dim = belief_dim
        self.positions = nn.Parameter(torch.zeros(self.config.count, belief_dim))
        day = CALENDAR_WIDTH + self.config.news_dim
        self.linear = nn.Linear(belief_dim + 1 + 2 * day, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        # M of c_k^T M [d_t, d_{t+1}]; None when the days move every prototype alike.
        self.mixing: nn.Linear | None = None
        if self.config.interactions:
            self.mixing = nn.Linear(2 * day, belief_dim, bias=False)
            nn.init.zeros_(self.mixing.weight)
        self.register_buffer("temperature", torch.ones(()))
        self.register_buffer("count_center", torch.zeros(()))

    @property
    def action_dim(self) -> int:
        """Width of a transition's action: both days' news."""
        return 2 * self.config.news_dim

    def set_prototypes(self, users: Tensor, generator: torch.Generator) -> None:
        """Start the prototypes on ``K`` distinct users and set the temperature.

        Args:
            users: ``(U, d)`` users of some training windows, ``U > K``.
            generator: Draws which users.

        Raises:
            ValueError: If there are not more users than prototypes, or every
                user sits on a prototype.
        """
        count = self.config.count
        if users.shape[0] <= count:
            raise ValueError(f"{count} prototypes need more than {users.shape[0]} users")
        order = torch.randperm(users.shape[0], generator=generator).to(users.device)
        with torch.no_grad():
            self.positions.copy_(users[order[:count]])
        self.fit_temperature(users[order[count:]])

    def fit_temperature(self, users: Tensor) -> None:
        """Set ``tau`` so that ``users`` go to ``cells_per_user`` prototypes on average.

        The spread grows with ``tau``, from one prototype to all of them, so a
        bisection on ``log tau`` finds it.

        Args:
            users: ``(U, d)`` users of some training windows.

        Raises:
            ValueError: If every user sits as near to one prototype as to another.
        """
        with torch.no_grad():
            distances = torch.cdist(users, self.positions).square()
            gaps = distances - distances.min(dim=1, keepdim=True).values
            scale = float(gaps[gaps > 0].median()) if bool((gaps > 0).any()) else 0.0
            if scale <= 0.0:
                raise ValueError("users sit as near to every prototype: no temperature to set")
            target = math.log(self.config.cells_per_user)
            low, high = math.log(scale) - 14.0, math.log(scale) + 14.0
            for _ in range(TEMPERATURE_STEPS):
                middle = (low + high) / 2
                log_share = torch.log_softmax(-distances / math.exp(middle), dim=1)
                entropy = -(log_share.exp() * log_share).sum(dim=1)
                spread = float(entropy.exp().mean().log())
                low, high = (middle, high) if spread < target else (low, middle)
            self.temperature.fill_(math.exp((low + high) / 2))

    def set_center(self, mean_log_users: float) -> None:
        """Centre the log-count input on a training window's mean count per prototype."""
        self.count_center.fill_(mean_log_users - math.log(self.config.count))

    def log_assignment(self, points: Tensor) -> Tensor:
        """``(U, K)`` ``log a_ik``, each user's log share of every prototype."""
        distances = torch.cdist(points, self.positions).square()
        return torch.log_softmax(-distances / self.temperature, dim=1)

    def forward(
        self,
        log_counts: Tensor,
        phase: Tensor,
        next_phase: Tensor,
        action: Tensor | None = None,
    ) -> Tensor:
        """``(B, K)`` every prototype's predicted log count in the next window.

        Args:
            log_counts: ``(B, K)`` every window's log count of every prototype.
            phase: ``(B, 4)`` each window's calendar phase.
            next_phase: ``(B, 4)`` each next window's calendar phase.
            action: ``(B, 2 * news_dim)`` each window's news, then the next
                window's; both days quiet (zeros) when omitted.

        Raises:
            ValueError: If an action is given to a predictor that reads none.
        """
        width = self.config.news_dim
        days = [phase, next_phase]
        if width:
            if action is None:
                action = phase.new_zeros(phase.shape[0], 2 * width)
            days = [phase, action[:, :width], next_phase, action[:, width:]]
        elif action is not None:
            raise ValueError("this predictor reads no action")
        windows, count = log_counts.shape
        both = torch.cat(days, dim=1)
        inputs = torch.cat(
            [
                self.positions.unsqueeze(0).expand(windows, count, -1),
                (log_counts - self.count_center).unsqueeze(2),
                both.unsqueeze(1).expand(windows, count, -1),
            ],
            dim=2,
        )
        change: Tensor = self.linear(inputs).squeeze(2)
        if self.mixing is not None:
            change = change + self.mixing(both) @ self.positions.T
        return log_counts + change
