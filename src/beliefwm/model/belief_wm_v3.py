"""BeliefWMv3: the crowd's beliefs stay put; the predictor says who comes back, and how many.

The encoder is BeliefWMv1's. The predictor is a
:class:`~beliefwm.module.reweighting.ReweightingPredictor`: it keeps today's
users where they are and gives each one a weight, how many people like them come
tomorrow -- the ratio of how active their kind is tomorrow to how active it is
today, times the forum's pull back to its usual size. The weights' sum is
tomorrow's number of users and their proportions tomorrow's composition, so the
news of both days, when given, enters the prediction itself: it can bring more
people, and more of some kinds than of others.

Three losses, on pairs of consecutive windows:

* **prediction** -- sliced Wasserstein distance between today's users weighted
  by the prediction (normalised to one) and tomorrow's users (each weighing the
  same), averaged over the batch's windows;
* **mass** -- squared error of the predicted change of log active users
  (``log`` of the weights' sum minus ``log`` of today's users);
* **anti-collapse** -- RDMReg on every post belief of the batch, as in BeliefWMv1.

Both windows go through the same encoder with gradients on both sides: no
stop-gradient and no target network. Stance scores never enter training. There
is no user-consistency term: it acts only when one user posts several times in a
window. Training uses consecutive windows only (stride 1).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from beliefwm.loss.anticollapse import rdmreg
from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.loss.volume import log_volume_error
from beliefwm.model.batch import TransitionBatch, WindowBatch
from beliefwm.model.belief_wm_v1 import LossRandomness, LossTerms
from beliefwm.model.config import BeliefWMv3Config
from beliefwm.module.encoder import BeliefEncoder
from beliefwm.module.measure import Measure
from beliefwm.module.pooling import user_means
from beliefwm.module.reweighting import ReweightingPredictor


class BeliefWMv3(nn.Module):
    """Belief encoder plus reweighting predictor, with their training losses.

    Args:
        config: The model and loss configuration.
    """

    def __init__(self, config: BeliefWMv3Config | None = None) -> None:
        super().__init__()
        self.config = config or BeliefWMv3Config()
        self.encoder = BeliefEncoder(self.config.encoder)
        self.predictor = ReweightingPredictor(self.config.encoder.belief_dim, self.config.predictor)

    def users(self, windows: WindowBatch) -> Tensor:
        """``(U, d)`` one belief per author of the batch's windows."""
        return user_means(self.encoder(windows.embeddings), windows.post_user, windows.num_users)

    def log_weights(
        self,
        users: Tensor,
        windows: WindowBatch,
        log_users: Tensor,
        phase: Tensor,
        next_phase: Tensor,
        action: Tensor | None = None,
    ) -> Tensor:
        """``(U,)`` each user's log weight in the next window.

        Args:
            users: ``(U, d)`` the windows' authors (see :meth:`users`).
            windows: The windows the authors come from.
            log_users: ``(B,)`` each window's log active users.
            phase: ``(B, 4)`` each window's calendar phase.
            next_phase: ``(B, 4)`` each next window's calendar phase.
            action: ``(B, A)`` both days' news, for a predictor that reads it.
        """
        log_weights: Tensor = self.predictor(
            users, windows.user_window, log_users, phase, next_phase, action
        )
        return log_weights

    def loss(self, batch: TransitionBatch, randomness: LossRandomness) -> LossTerms:
        """The weighted training losses of one batch of consecutive window pairs.

        Raises:
            ValueError: If the stride is not 1 or the batch carries no volumes.
        """
        if batch.stride != 1:
            raise ValueError(f"BeliefWMv3 trains on consecutive windows, got stride {batch.stride}")
        volume = batch.volume
        if volume is None or volume.source_phase is None:
            raise ValueError("BeliefWMv3 needs the batch's volumes and both windows' phases")
        source, target = batch.source, batch.target
        beliefs = self.encoder(source.embeddings)
        target_beliefs = self.encoder(target.embeddings)
        users = user_means(beliefs, source.post_user, source.num_users)
        target_users = user_means(target_beliefs, target.post_user, target.num_users)
        log_weights = self.log_weights(
            users, source, volume.log_users, volume.source_phase, volume.phase, volume.action
        )
        directions = unit_directions(
            self.config.encoder.belief_dim,
            self.config.prediction_slices,
            randomness.slices,
            users.device,
        )
        shape = users.new_zeros(())
        changes = []
        for (start, end), (low, high) in zip(source.segments(), target.segments(), strict=True):
            window = log_weights[start:end]
            proportions = torch.softmax(window, dim=0)
            shape = shape + sliced_wasserstein(
                Measure(users[start:end], proportions), target_users[low:high], directions
            )
            changes.append(torch.logsumexp(window, dim=0) - math.log(end - start))
        mass = log_volume_error(torch.stack(changes), volume.change)
        anticollapse = rdmreg(
            torch.cat([beliefs, target_beliefs], dim=0),
            self.config.target,
            randomness.slices,
            randomness.target,
        )
        weights = self.config.weights
        return LossTerms(
            prediction=weights.prediction * shape / source.num_windows,
            anticollapse=weights.anticollapse * anticollapse,
            mass=weights.mass * mass,
        )
