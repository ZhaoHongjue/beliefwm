"""BeliefWMv4: the crowd as counts on learned prototypes, each predicted from its own.

The encoder is BeliefWMv1's. The predictor is a
:class:`~beliefwm.module.prototypes.PrototypePredictor`: ``K`` learned
prototypes, a soft assignment of every user to them, and a linear equation that
predicts each prototype's count tomorrow from its position, its count today and
the two days' calendar and news. The predicted counts' sum is tomorrow's number
of users and their proportions tomorrow's composition.

The losses, on pairs of consecutive windows:

* **prediction** -- sliced Wasserstein distance between the prototypes weighted
  by their predicted proportions and tomorrow's users (each weighing the same),
  averaged over the batch's windows. It also keeps the prototypes where the
  users are;
* **mass** -- squared error of the predicted change of log active users
  (``log`` of the predicted counts' sum minus ``log`` of today's users);
* **anti-collapse** -- RDMReg on every post belief of the batch, as in BeliefWMv1;
* **user consistency** (optional, off at weight 0) -- one person's posts
  together, different people apart, as in BeliefWMv1. The other losses reward
  whatever tells the days apart, which is the topic; this one keeps what stays
  with a person, which is where the stance is.

Both windows go through the same encoder with gradients on both sides: no
stop-gradient and no target network. Stance scores never enter training.
Training uses consecutive windows only (stride 1).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from beliefwm.loss.anticollapse import rdmreg
from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.loss.user_consistency import user_consistency
from beliefwm.loss.volume import log_volume_error
from beliefwm.model.batch import TransitionBatch, WindowBatch
from beliefwm.model.belief_wm_v1 import LossRandomness, LossTerms
from beliefwm.model.config import BeliefWMv4Config
from beliefwm.module.encoder import BeliefEncoder
from beliefwm.module.measure import Measure
from beliefwm.module.pooling import user_means
from beliefwm.module.prototypes import PrototypePredictor


def window_log_counts(log_assignment: Tensor, windows: WindowBatch) -> Tensor:
    """``(B, K)`` every window's log count of every prototype: ``log sum_i a_ik``."""
    return torch.stack(
        [torch.logsumexp(log_assignment[start:end], dim=0) for start, end in windows.segments()]
    )


class BeliefWMv4(nn.Module):
    """Belief encoder plus prototype predictor, with their training losses.

    Args:
        config: The model and loss configuration.
    """

    def __init__(self, config: BeliefWMv4Config | None = None) -> None:
        super().__init__()
        self.config = config or BeliefWMv4Config()
        self.encoder = BeliefEncoder(self.config.encoder)
        self.predictor = PrototypePredictor(self.config.encoder.belief_dim, self.config.predictor)
        self.stance_head: nn.Linear | None = None
        if self.config.weights.stance:
            self.stance_head = nn.Linear(self.config.encoder.belief_dim, 1)

    def users(self, windows: WindowBatch) -> Tensor:
        """``(U, d)`` one belief per author of the batch's windows."""
        return user_means(self.encoder(windows.embeddings), windows.post_user, windows.num_users)

    def forecast(
        self,
        users: Tensor,
        windows: WindowBatch,
        phase: Tensor,
        next_phase: Tensor,
        action: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Today's assignment and counts, and tomorrow's predicted counts.

        Args:
            users: ``(U, d)`` the windows' authors (see :meth:`users`).
            windows: The windows the authors come from.
            phase: ``(B, 4)`` each window's calendar phase.
            next_phase: ``(B, 4)`` each next window's calendar phase.
            action: ``(B, A)`` both days' news, for a predictor that reads it.

        Returns:
            ``(U, K)`` log assignment, ``(B, K)`` log counts today and
            ``(B, K)`` predicted log counts tomorrow.
        """
        log_assignment = self.predictor.log_assignment(users)
        log_counts = window_log_counts(log_assignment, windows)
        predicted: Tensor = self.predictor(log_counts, phase, next_phase, action)
        return log_assignment, log_counts, predicted

    def log_weights(
        self,
        users: Tensor,
        windows: WindowBatch,
        log_users: Tensor,
        phase: Tensor,
        next_phase: Tensor,
        action: Tensor | None = None,
    ) -> Tensor:
        """``(U,)`` each user's log weight in the next window: ``log sum_k a_ik n_k' / n_k``.

        Every user carries their prototypes' predicted change, so the weights
        add up to the predicted counts' sum. ``log_users`` is not read (the
        counts carry it); it keeps the signature of BeliefWMv3's.
        """
        del log_users
        log_assignment, log_counts, predicted = self.forecast(
            users, windows, phase, next_phase, action
        )
        change = (predicted - log_counts)[windows.user_window]
        return torch.logsumexp(log_assignment + change, dim=1)

    def loss(self, batch: TransitionBatch, randomness: LossRandomness) -> LossTerms:
        """The weighted training losses of one batch of consecutive window pairs.

        Raises:
            ValueError: If the stride is not 1 or the batch carries no volumes
                and phases.
        """
        if batch.stride != 1:
            raise ValueError(f"BeliefWMv4 trains on consecutive windows, got stride {batch.stride}")
        volume = batch.volume
        if volume is None or volume.source_phase is None:
            raise ValueError("BeliefWMv4 needs the batch's volumes and both windows' phases")
        source, target = batch.source, batch.target
        beliefs = self.encoder(source.embeddings)
        target_beliefs = self.encoder(target.embeddings)
        users = user_means(beliefs, source.post_user, source.num_users)
        target_users = user_means(target_beliefs, target.post_user, target.num_users)
        _, _, predicted = self.forecast(
            users, source, volume.source_phase, volume.phase, volume.action
        )
        directions = unit_directions(
            self.config.encoder.belief_dim,
            self.config.prediction_slices,
            randomness.slices,
            users.device,
        )
        positions = self.predictor.positions
        shape = users.new_zeros(())
        changes = []
        segments = zip(source.segments(), target.segments(), strict=True)
        for window, ((start, end), (low, high)) in enumerate(segments):
            proportions = torch.softmax(predicted[window], dim=0)
            shape = shape + sliced_wasserstein(
                Measure(positions, proportions), target_users[low:high], directions
            )
            changes.append(torch.logsumexp(predicted[window], dim=0) - math.log(end - start))
        mass = log_volume_error(torch.stack(changes), volume.change)
        anticollapse = rdmreg(
            torch.cat([beliefs, target_beliefs], dim=0),
            self.config.target,
            randomness.slices,
            randomness.target,
        )
        weights = self.config.weights
        consistency = None
        if weights.user_consistency:
            consistency = weights.user_consistency * self._consistency(
                (beliefs, users, source), (target_beliefs, target_users, target)
            )
        stance = None
        if self.stance_head is not None:
            stance = weights.stance * self._stance_error(
                torch.cat([users, target_users]), source.user_stance, target.user_stance
            )
        return LossTerms(
            prediction=weights.prediction * shape / source.num_windows,
            anticollapse=weights.anticollapse * anticollapse,
            user_consistency=consistency,
            mass=weights.mass * mass,
            stance=stance,
        )

    def _stance_error(self, users: Tensor, *stances: Tensor | None) -> Tensor:
        """Mean squared error of the stance readout over the authors with a score.

        Raises:
            ValueError: If a window batch carries no stance scores.
        """
        if self.stance_head is None or any(stance is None for stance in stances):
            raise ValueError("the stance loss needs batches with stance scores")
        observed = torch.cat([stance for stance in stances if stance is not None])
        scored = ~torch.isnan(observed)
        if not bool(scored.any()):
            return users.new_zeros(())
        predicted: Tensor = self.stance_head(users[scored]).squeeze(1)
        return (predicted - observed[scored]).square().mean()

    @staticmethod
    def _consistency(*sides: tuple[Tensor, Tensor, WindowBatch]) -> Tensor:
        """Mean user-consistency loss of the given (post beliefs, users, windows)."""
        terms = [
            user_consistency(
                beliefs, windows.post_user, users, windows.user_window, windows.num_windows
            )
            for beliefs, users, windows in sides
        ]
        return torch.stack(terms).mean()
