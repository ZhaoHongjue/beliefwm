"""BeliefWMv6: a linear belief encoder, stance prototypes and a composition predictor.

An item's language-model embedding goes through one linear map to a belief
vector. ``K`` prototypes are learned directions of the same space, and a belief
is assigned softly to them (cosine similarity over a temperature, as in SwAV).
A window's crowd is its slots, each the mean belief of what one user endorsed
in the window; the window's *composition* is the crowd's mean assignment.

Two losses share the encoder and the prototypes:

* **person** -- half of a user's retweets predicts the balanced (Sinkhorn)
  assignment of the other half, read by a slowly moving copy of the encoder.
  The topic of the day cannot tell two people apart, a stance can, so this is
  what puts stances rather than topics on the prototypes.
* **dynamics** -- the compositions of the windows so far predict the next
  window's composition as the slow encoder sees it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from beliefwm.reactions.belief_map import balanced_assignment


@dataclass(frozen=True, slots=True)
class V6Config:
    """Shape of a BeliefWMv6.

    Attributes:
        input_dim: Width of the language model's embedding.
        belief_dim: Width of a belief.
        prototypes: Number of prototypes ``K``.
        temperature: Temperature of the assignment.
        sharpening: The person target is sharpened by it before balancing.
        momentum: Share of the slow encoder kept at every update.
        hidden: Hidden width of the encoder; 0 is the linear encoder.
        balance: Whether the person target is balanced over the batch (Sinkhorn);
            otherwise it is only sharpened.
        balance_strength: 1 is Sinkhorn's equal mass on every prototype; below
            1 the equal masses are a soft constraint and prototypes may differ
            in size (see ``balanced_assignment``).
        swapped: The person loss of SwAV: each half predicts the balanced
            assignment of the other, both read by the encoder itself (no slow
            encoder in the loss).
        gain: How the predictor weighs a new window against its state:
            ``"count"`` by the window's users, ``N / (N + n0)``; ``"constant"``
            one learned weight for every window; ``"none"`` the state is the
            last window alone; ``"kalman"`` the Kalman gain, from the
            uncertainty of the state and the noise of a window of ``N`` users.
    """

    input_dim: int
    belief_dim: int = 16
    prototypes: int = 16
    temperature: float = 0.1
    sharpening: float = 0.5
    momentum: float = 0.99
    hidden: int = 0
    balance: bool = True
    balance_strength: float = 1.0
    swapped: bool = False
    gain: str = "kalman"

    def __post_init__(self) -> None:
        if self.gain not in ("count", "constant", "none", "kalman"):
            raise ValueError(f"unknown gain {self.gain!r}")


def segment_mean(values: Tensor, segment: Tensor, count: int) -> Tensor:
    """Mean of ``values`` rows per segment id, ``(count, D)``."""
    total = values.new_zeros(count, values.shape[1]).index_add_(0, segment, values)
    size = values.new_zeros(count).index_add_(0, segment, values.new_ones(segment.shape[0]))
    return total / size.clamp_min(1.0)[:, None]


def centred_log(share: Tensor) -> Tensor:
    """Centred log-ratio coordinates of compositions ``(..., K)``."""
    log = share.clamp_min(1e-9).log()
    return log - log.mean(dim=-1, keepdim=True)


class CompositionPredictor(nn.Module):
    """The coming windows' compositions from the windows so far.

    A window's composition is a noisy reading of the state of the conversation,
    a deviation ``s`` from the usual composition:

        y_t = clr(pi_t) - usual
        g_t = N_t / (N_t + n0)
        s_t = (1 - g_t) * rho * s_{t-1} + g_t * y_t
        clr(pi_{t+h}) = usual + rho^h * s_t

    ``rho`` is how much of a deviation survives one window. ``g_t`` is how much
    a window is trusted against the state carried so far: a window of ``n0``
    users counts as much as everything before it, a night window of thirty
    users barely moves the state, and a window with fewer than the minimum
    updates nothing (the state only decays through it).

    With the ``"kalman"`` gain the same recursion also carries the variance
    ``P`` of the state (one number, the same for every coordinate):

        s_t = rho * s_{t-1} + process noise of variance q
        y_t = s_t + reading noise of variance r / N_t
        P_t^- = rho^2 * P_{t-1} + q
        g_t = P_t^- / (P_t^- + r / N_t) = N_t / (N_t + r / P_t^-)
        P_t = (1 - g_t) * P_t^-

    so ``n0`` of the count gain is ``r / P^-`` frozen at its steady value, and
    a forecast comes with a variance (:meth:`spread_ahead`). The forecast error
    fixes ``q`` and ``r`` only up to a common factor; :meth:`set_scale` sets it.
    """

    def __init__(self, config: V6Config) -> None:
        super().__init__()
        self.config = config
        self.usual = nn.Parameter(torch.zeros(config.prototypes))
        self.raw_decay = nn.Parameter(torch.tensor(2.0))
        self.raw_gain = nn.Parameter(torch.tensor(0.0))
        self.log_pseudo = nn.Parameter(torch.tensor(5.0))
        self.log_process = nn.Parameter(torch.tensor(-4.0))
        self.log_noise = nn.Parameter(torch.tensor(1.0))

    @property
    def decay(self) -> Tensor:
        """``rho``: the share of a deviation that survives one window."""
        return torch.sigmoid(self.raw_decay)

    @property
    def pseudo_count(self) -> Tensor:
        """``n0``: the users a window needs to count as much as the carried state."""
        return self.log_pseudo.exp()

    @property
    def process(self) -> Tensor:
        """``q``: variance of what one window adds to the state."""
        return self.log_process.exp()

    @property
    def noise(self) -> Tensor:
        """``r``: variance of a window's reading of the state, times its users."""
        return self.log_noise.exp()

    def gain(self, users: Tensor) -> Tensor:
        """Weight of a window of ``users`` users against the carried state, same shape."""
        if self.config.gain == "count":
            return users / (users + self.pseudo_count)
        if self.config.gain == "constant":
            return torch.sigmoid(self.raw_gain).expand_as(users)
        return torch.ones_like(users)

    def forward(self, share: Tensor, users: Tensor, min_users: int) -> Tensor:
        """The state after each of a run of consecutive windows, starting from zero.

        Args:
            share: ``(B, L, K)`` compositions of ``L`` consecutive windows.
            users: ``(B, L)`` users of every window.
            min_users: Windows with fewer users are not read.

        Returns:
            ``(B, L, K)`` states.
        """
        return self.filter(share, users, min_users)[0]

    def filter(self, share: Tensor, users: Tensor, min_users: int) -> tuple[Tensor, Tensor]:
        """The state after each window and its variance (the Kalman gain only).

        Returns:
            ``(B, L, K)`` states and ``(B, L)`` their variances; without the
            Kalman gain the variances are those of a state that is never read.
        """
        observed = centred_log(share) - self.usual
        decay = self.decay
        kalman = self.config.gain == "kalman"
        gain = users if kalman else self.gain(users)
        current = share.new_zeros(share.shape[0], share.shape[2])
        spread = (self.process / (1.0 - decay**2 + 1e-6)).expand(share.shape[0])
        states, spreads = [], []
        for step in range(share.shape[1]):
            carried = decay * current
            prior = decay**2 * spread + self.process
            read = users[:, step] >= min_users
            if kalman:
                weight = prior / (prior + self.noise / users[:, step].clamp_min(1.0))
            else:
                weight = gain[:, step]
            updated = (1.0 - weight[:, None]) * carried + weight[:, None] * observed[:, step]
            current = torch.where(read[:, None], updated, carried)
            spread = torch.where(read, (1.0 - weight) * prior, prior) if kalman else prior
            states.append(current)
            spreads.append(spread)
        return torch.stack(states, dim=1), torch.stack(spreads, dim=1)

    def spread_ahead(self, spreads: Tensor, horizon: int = 1) -> Tensor:
        """Variance of the state ``horizon`` windows after states of variance ``spreads``."""
        kept = self.decay ** (2 * horizon)
        return kept * spreads + self.process * (1.0 - kept) / (1.0 - self.decay**2 + 1e-6)

    @torch.no_grad()
    def set_scale(self, share: Tensor, users: Tensor, min_users: int) -> float:
        """Scale ``q`` and ``r`` so that the one-step errors of a series have unit z-scores.

        The gain depends on ``q / r`` only, so the forecasts do not change.

        Args:
            share: ``(L, K)`` compositions of consecutive windows.
            users: ``(L,)`` their users.
            min_users: Windows with fewer users are neither read nor counted.

        Returns:
            The factor both variances were multiplied by.
        """
        states, spreads = self.filter(share[None], users[None], min_users)
        predicted = self.decay * states[0, :-1]
        variance = self.spread_ahead(spreads[0, :-1]) + self.noise / users[1:].clamp_min(1.0)
        error = centred_log(share[1:]) - self.usual - predicted
        counted = users[1:] >= min_users
        factor = (error[counted] ** 2 / variance[counted, None]).mean()
        self.log_process.add_(factor.log())
        self.log_noise.add_(factor.log())
        return float(factor)

    def ahead(self, states: Tensor, horizon: int = 1) -> Tensor:
        """Log compositions forecast ``horizon`` windows after each ``(..., K)`` state."""
        return functional.log_softmax(self.usual + self.decay**horizon * states, dim=-1)


class BeliefWMv6(nn.Module):
    """Encoder, slow encoder, prototypes and predictor."""

    def __init__(self, config: V6Config) -> None:
        super().__init__()
        self.config = config
        if config.hidden:
            self.encoder: nn.Module = nn.Sequential(
                nn.Linear(config.input_dim, config.hidden),
                nn.GELU(),
                nn.Linear(config.hidden, config.belief_dim),
            )
        else:
            self.encoder = nn.Linear(config.input_dim, config.belief_dim, bias=False)
        self.slow_encoder = copy.deepcopy(self.encoder)
        for parameter in self.slow_encoder.parameters():
            parameter.requires_grad_(False)
        self.prototypes = nn.Parameter(torch.randn(config.prototypes, config.belief_dim))
        self.predictor = CompositionPredictor(config)

    def unit_prototypes(self) -> Tensor:
        """``(K, D)`` prototypes on the unit sphere."""
        return functional.normalize(self.prototypes, dim=1)

    def scores(self, beliefs: Tensor) -> Tensor:
        """``(N, K)`` cosine similarity to every prototype over the temperature."""
        unit = functional.normalize(beliefs, dim=1)
        return unit @ self.unit_prototypes().T / self.config.temperature

    def beliefs(self, embeddings: Tensor, *, slow: bool = False) -> Tensor:
        """Beliefs of items given their ``(..., input_dim)`` embeddings."""
        encoder = self.slow_encoder if slow else self.encoder
        out: Tensor = encoder(embeddings)
        return out

    def compositions(
        self,
        embeddings: Tensor,
        slot: Tensor,
        slot_window: Tensor,
        windows: int,
        *,
        slow: bool = False,
    ) -> Tensor:
        """``(windows, K)`` compositions of several windows' crowds.

        Args:
            embeddings: ``(V, input_dim)`` event items of the windows.
            slot: ``(V,)`` slot of every event, numbered from zero.
            slot_window: ``(S,)`` window of every slot, in ``[0, windows)``.
            windows: Number of windows.
            slow: Read with the slow encoder.
        """
        users = segment_mean(self.beliefs(embeddings, slow=slow), slot, slot_window.shape[0])
        assignment = functional.softmax(self.scores(users), dim=1)
        return segment_mean(assignment, slot_window, windows)

    def person_loss(self, context: Tensor, target: Tensor) -> Tensor:
        """One half of each user's retweets predicts the other half's balanced assignment.

        Args:
            context: ``(B, S, input_dim)`` embeddings of each user's context items.
            target: ``(B, S, input_dim)`` embeddings of the same users' target items.
        """
        scores = self.scores(self.beliefs(context).mean(dim=1))
        if self.config.swapped:
            other = self.scores(self.beliefs(target).mean(dim=1))
            return 0.5 * (self._cross(other.detach(), scores) + self._cross(scores.detach(), other))
        with torch.no_grad():
            goal = self.scores(self.beliefs(target, slow=True).mean(dim=1))
        return self._cross(goal, scores)

    def _cross(self, goal_scores: Tensor, scores: Tensor) -> Tensor:
        """Cross-entropy of the assignment from the sharpened, balanced one of ``goal_scores``."""
        with torch.no_grad():
            if self.config.balance:
                goal = balanced_assignment(
                    goal_scores, self.config.sharpening, self.config.balance_strength
                )
            else:
                goal = functional.softmax(goal_scores / self.config.sharpening, dim=1)
        return -(goal * functional.log_softmax(scores, dim=1)).sum(dim=1).mean()

    @torch.no_grad()
    def update_slow(self) -> None:
        """Move the slow encoder a step toward the encoder."""
        momentum = self.config.momentum
        pairs = zip(self.slow_encoder.parameters(), self.encoder.parameters(), strict=True)
        for slow, fast in pairs:
            slow.mul_(momentum).add_(fast, alpha=1.0 - momentum)
