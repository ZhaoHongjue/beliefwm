"""The belief map: a tweet's language-model embedding becomes a point on a low-dimensional map.

The encoder is a small network on top of a frozen language model's sentence
embedding. A user's belief is the mean of the points of what they endorsed.
Training is a joint-embedding prediction over endorsements, with no stance
label anywhere: a user's endorsed items are cut into two disjoint halves, the
*context* and the *target*; the online encoder reads the context, a slowly
moving copy (the target encoder) reads the target, and the context belief has
to predict where the target belief falls among ``K`` prototypes, which are
learned points of the same map:

    p_k(b) = softmax_k(-|b - c_k|^2 / tau)

The target's assignment is balanced over the batch (Sinkhorn, as in SwAV), so
every prototype stands for the same share of users. That is what stops the map
from collapsing, and it is why the map describes the divisions of the whole
population: a variance penalty alone lets a small, very distinct group take an
axis for itself.

Only what one half of a person's endorsements says about the other half
survives: that is the person's stable position. The topic of the day does not,
because it does not tell two people apart.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn
from torch.nn import functional

SINKHORN_ITERATIONS: Final = 3
SOFT_SINKHORN_ITERATIONS: Final = 10


@dataclass(frozen=True, slots=True)
class BeliefMapConfig:
    """Shape of the belief map.

    Attributes:
        input_dim: Width of the language model's embedding.
        belief_dim: Dimensions of the map; 2 can be drawn directly.
        hidden: Width of the encoder's two hidden layers.
        prototypes: Number of prototypes ``K``.
        temperature: ``tau`` of the assignment to prototypes.
        sharpening: The target's assignment uses ``tau * sharpening`` before it
            is balanced; below 1 the target is sharper than the prediction.
        momentum: How much of the target encoder is kept at every update.
    """

    input_dim: int
    belief_dim: int = 2
    hidden: int = 256
    prototypes: int = 32
    temperature: float = 0.5
    sharpening: float = 0.5
    momentum: float = 0.99


def balanced_assignment(scores: Tensor, sharpening: float, strength: float = 1.0) -> Tensor:
    """Soft assignment of a batch to the prototypes with equal mass on each.

    Args:
        scores: ``(B, K)`` log-scores of every user for every prototype.
        sharpening: Scores are divided by it first.
        strength: 1 holds every prototype to the same mass (Sinkhorn). Below 1
            the equal masses are a soft constraint (unbalanced transport with a
            KL penalty of weight ``strength / (1 - strength)`` times the
            entropy's): prototypes may differ in size at a price. 0 is no balance.

    Returns:
        ``(B, K)`` rows summing to one; with ``strength`` 1 every column sums
        to about ``B / K``.
    """
    log_plan = scores / sharpening
    if strength == 1.0:
        for _ in range(SINKHORN_ITERATIONS):
            log_plan = log_plan - torch.logsumexp(log_plan, dim=0, keepdim=True)
            log_plan = log_plan - torch.logsumexp(log_plan, dim=1, keepdim=True)
        return log_plan.exp()
    rows = torch.zeros(log_plan.shape[0], 1, dtype=log_plan.dtype, device=log_plan.device)
    for _ in range(SOFT_SINKHORN_ITERATIONS):
        columns = -strength * torch.logsumexp(log_plan + rows, dim=0, keepdim=True)
        rows = -torch.logsumexp(log_plan + columns, dim=1, keepdim=True)
    return (log_plan + columns + rows).exp()


class BeliefMap(nn.Module):
    """Encoder, target encoder and prototypes of the belief map."""

    def __init__(self, config: BeliefMapConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.hidden),
            nn.GELU(),
            nn.Linear(config.hidden, config.belief_dim),
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        self.prototypes = nn.Parameter(torch.randn(config.prototypes, config.belief_dim))

    def encode(self, embeddings: Tensor) -> Tensor:
        """Points on the map of items given their ``(..., input_dim)`` embeddings."""
        points: Tensor = self.encoder(embeddings)
        return points

    def scores(self, beliefs: Tensor) -> Tensor:
        """``(B, K)`` log-scores: minus the squared distance to each prototype over ``tau``."""
        distance = (beliefs[:, None, :] - self.prototypes[None]).pow(2).sum(-1)
        return -distance / self.config.temperature

    def assignment(self, beliefs: Tensor) -> Tensor:
        """``(B, K)`` share of every belief on every prototype."""
        return functional.softmax(self.scores(beliefs), dim=1)

    def loss(self, context: Tensor, target: Tensor) -> Tensor:
        """Cross-entropy of the context's assignment against the target's balanced one.

        Args:
            context: ``(B, S, input_dim)`` embeddings of each user's context items.
            target: ``(B, S, input_dim)`` embeddings of the same users' target items.
        """
        belief = self.encode(context).mean(dim=1)
        with torch.no_grad():
            target_belief: Tensor = self.target_encoder(target).mean(dim=1)
            goal = balanced_assignment(self.scores(target_belief), self.config.sharpening)
        return -(goal * functional.log_softmax(self.scores(belief), dim=1)).sum(dim=1).mean()

    @torch.no_grad()
    def update_target(self) -> None:
        """Move the target encoder a step toward the online encoder."""
        momentum = self.config.momentum
        pairs = zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True)
        for slow, fast in pairs:
            slow.mul_(momentum).add_(fast, alpha=1.0 - momentum)


def user_beliefs(
    item_beliefs: Tensor, event_user: Tensor, event_item: Tensor, num_users: int
) -> tuple[Tensor, Tensor]:
    """Mean map position of the items behind each user's events.

    Args:
        item_beliefs: ``(I, D)`` positions of the items.
        event_user: ``(E,)`` user of every event.
        event_item: ``(E,)`` item of every event.
        num_users: Number of users ``U``.

    Returns:
        ``(U, D)`` beliefs (zero for users without events) and ``(U,)`` event counts.
    """
    counts = torch.zeros(num_users, dtype=item_beliefs.dtype).index_add_(
        0, event_user, torch.ones(event_user.shape[0], dtype=item_beliefs.dtype)
    )
    sums = torch.zeros(num_users, item_beliefs.shape[1], dtype=item_beliefs.dtype).index_add_(
        0, event_user, item_beliefs[event_item]
    )
    return sums / counts.clamp_min(1.0)[:, None], counts
