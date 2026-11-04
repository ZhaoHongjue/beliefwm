"""The mass head: how many people the next window brings, read off the crowd.

The predictor moves a crowd but keeps its total mass at one; the mass head
predicts what that leaves out, the change of the log number of active users over
one push, from

* the source crowd's state (per-dimension mean and variance of its beliefs);
* the source window's log users, centred on the training mean;
* the target window's calendar phase (daily and weekly sine and cosine);
* optionally the transition's news action.

It is linear and starts at zero, so an untrained head predicts "as many as now".
Trained jointly with the rest of the model, its gradient reaches the encoder:
the belief space is asked to carry what predicts who shows up.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from beliefwm.news.volume import CALENDAR_WIDTH


class MassHead(nn.Module):
    """Linear map to the change of the log number of active users.

    Args:
        state_size: Width of the crowd state (twice the belief dimension).
        action_dim: Width of the news action; 0 reads no news.
    """

    # Registered buffer, annotated so it types as a tensor.
    volume_center: Tensor

    def __init__(self, state_size: int, action_dim: int = 0) -> None:
        super().__init__()
        self.state_size = state_size
        self.action_dim = action_dim
        self.linear = nn.Linear(state_size + 1 + CALENDAR_WIDTH + action_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer("volume_center", torch.zeros(()))

    def set_center(self, mean_log_users: float) -> None:
        """Centre the log-users input on the training windows' mean."""
        self.volume_center.fill_(mean_log_users)

    def forward(
        self, states: Tensor, log_users: Tensor, phase: Tensor, action: Tensor | None = None
    ) -> Tensor:
        """``(B,)`` predicted change of the log number of active users.

        Args:
            states: ``(B, state_size)`` source crowd states.
            log_users: ``(B,)`` source windows' log active users.
            phase: ``(B, 4)`` target windows' calendar phase.
            action: ``(B, action_dim)`` the transitions' news; zeros when omitted.

        Raises:
            ValueError: If an action is given to a head that reads none.
        """
        parts = [states, (log_users - self.volume_center).unsqueeze(1), phase]
        if self.action_dim:
            parts.append(
                action if action is not None else states.new_zeros(states.shape[0], self.action_dim)
            )
        elif action is not None:
            raise ValueError("this mass head reads no action")
        change: Tensor = self.linear(torch.cat(parts, dim=1)).squeeze(1)
        return change
