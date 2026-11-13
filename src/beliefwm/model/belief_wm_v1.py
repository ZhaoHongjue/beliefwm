"""BeliefWMv1: the belief world model as it ran on texasgun, without news.

Each post's sentence embedding is encoded into a non-negative belief vector; a
window's posts collapse to one belief per author, and the authors form the
window's crowd. The predictor pushes the crowd one window forward by drift,
diffusion and turnover. Training compares the pushed crowd with the crowd that
actually came, and keeps the encoder from collapsing and anchored to authors:

* **prediction** -- sliced Wasserstein distance from each pushed crowd to its
  target window's crowd, averaged over the batch's windows;
* **anti-collapse** -- RDMReg on every post belief of the batch, source and
  target windows alike;
* **user consistency** -- the within- over across-author spread, averaged over
  the source and the target windows.

Source and target windows go through the same encoder with gradients on both
sides: no stop-gradient and no target network anywhere. Stance scores never
enter training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from beliefwm.loss.anticollapse import rdmreg
from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.loss.user_consistency import user_consistency
from beliefwm.model.batch import TransitionBatch, WindowBatch
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.module.encoder import BeliefEncoder
from beliefwm.module.measure import Measure
from beliefwm.module.pooling import user_means
from beliefwm.module.predictor import DensityPredictor


@dataclass(frozen=True, slots=True)
class LossRandomness:
    """The random streams one loss evaluation draws from.

    Separate streams keep the slice directions and the target draws independent
    of the order batches arrive in.

    Attributes:
        slices: CPU generator for every projection direction.
        target: Generator for the anti-collapse target sample.
        noise: CPU generator for the predictor's diffusion noise; ``None`` uses
            torch's global generator.
    """

    slices: torch.Generator
    target: np.random.Generator
    noise: torch.Generator | None = None


@dataclass(frozen=True, slots=True)
class LossTerms:
    """The weighted loss terms of one batch.

    Attributes:
        prediction: Weighted prediction loss.
        anticollapse: Weighted anti-collapse loss.
        user_consistency: Weighted user-consistency loss of a model that has
            it, else ``None``.
        mass: Weighted mass loss of a model that predicts it, else ``None``.
        stance: Weighted stance-readout loss of a model trained with it, else ``None``.
    """

    prediction: Tensor
    anticollapse: Tensor
    user_consistency: Tensor | None = None
    mass: Tensor | None = None
    stance: Tensor | None = None

    @property
    def total(self) -> Tensor:
        """The sum the optimiser minimises."""
        total = self.prediction
        if self.mass is not None:
            total = total + self.mass
        total = total + self.anticollapse
        if self.user_consistency is not None:
            total = total + self.user_consistency
        if self.stance is not None:
            total = total + self.stance
        return total

    def values(self) -> dict[str, float]:
        """Each present term as a plain number, for logging."""
        values = {
            "prediction": float(self.prediction.detach()),
            "anticollapse": float(self.anticollapse.detach()),
        }
        if self.user_consistency is not None:
            values["user_consistency"] = float(self.user_consistency.detach())
        if self.mass is not None:
            values["mass"] = float(self.mass.detach())
        if self.stance is not None:
            values["stance"] = float(self.stance.detach())
        return values


class BeliefWMv1(nn.Module):
    """Belief encoder plus density predictor, with their training losses.

    Args:
        config: The model and loss configuration; the texasgun recipe by default.
    """

    def __init__(self, config: BeliefWMv1Config | None = None) -> None:
        super().__init__()
        self.config = config or BeliefWMv1Config()
        self.encoder = BeliefEncoder(self.config.encoder)
        self.predictor = DensityPredictor(self.config.encoder.belief_dim, self.config.predictor)

    def crowd(self, embeddings: Tensor, post_user: Tensor, num_users: int) -> Measure:
        """One window's crowd: one belief per author, each weighing the same.

        Args:
            embeddings: ``(P, input_dim)`` the window's post embeddings.
            post_user: ``(P,)`` author slot of each post, in ``[0, num_users)``.
            num_users: Authors in the window.
        """
        return Measure.uniform(user_means(self.encoder(embeddings), post_user, num_users))

    def step(self, crowd: Measure, generator: torch.Generator | None = None) -> Measure:
        """The crowd one window later."""
        pushed: Measure = self.predictor(crowd, generator)
        return pushed

    def rollout(
        self, crowd: Measure, horizon: int, generator: torch.Generator, *, cap: int = 4096
    ) -> list[Measure]:
        """The crowd after each of ``horizon`` pushes, the model running on its own.

        Every push adds the turnover reservoir's points; once a crowd holds more
        than ``cap`` points it is resampled down to ``cap`` before the next push.
        The returned crowds are the ones before any resampling.
        """
        crowds: list[Measure] = []
        current = crowd
        for _ in range(horizon):
            current = self.step(current, generator)
            crowds.append(current)
            if current.size > cap:
                current = current.resample(cap, generator)
        return crowds

    def loss(self, batch: TransitionBatch, randomness: LossRandomness) -> LossTerms:
        """The weighted training losses of one batch of window pairs.

        Raises:
            ValueError: If the source and target batches differ in window count.
        """
        source, target = batch.source, batch.target
        beliefs = self.encoder(source.embeddings)
        target_beliefs = self.encoder(target.embeddings)
        users = user_means(beliefs, source.post_user, source.num_users)
        target_users = user_means(target_beliefs, target.post_user, target.num_users)
        weights = self.config.weights
        states = self._states(batch, users)
        prediction = self._prediction(source, target, users, target_users, batch.stride, randomness)
        mass = None if states is None else self._mass(batch, states)
        anticollapse = rdmreg(
            torch.cat([beliefs, target_beliefs], dim=0),
            self.config.target,
            randomness.slices,
            randomness.target,
        )
        consistency = (
            user_consistency(
                beliefs, source.post_user, users, source.user_window, source.num_windows
            )
            + user_consistency(
                target_beliefs,
                target.post_user,
                target_users,
                target.user_window,
                target.num_windows,
            )
        ) / 2.0
        return LossTerms(
            prediction=weights.prediction * prediction,
            anticollapse=weights.anticollapse * anticollapse,
            user_consistency=weights.user_consistency * consistency,
            mass=mass,
        )

    def _states(self, batch: TransitionBatch, users: Tensor) -> Tensor | None:
        """Source crowd states for a mass head; BeliefWMv1 has none."""
        return None

    def _mass(self, batch: TransitionBatch, states: Tensor) -> Tensor:
        """The weighted mass loss of a model with a mass head.

        Raises:
            NotImplementedError: Always; BeliefWMv1 has no mass head.
        """
        raise NotImplementedError("BeliefWMv1 has no mass head")

    def _prediction(
        self,
        source: WindowBatch,
        target: WindowBatch,
        users: Tensor,
        target_users: Tensor,
        stride: int,
        randomness: LossRandomness,
    ) -> Tensor:
        """Mean sliced distance from each pushed source crowd to its target crowd."""
        directions = unit_directions(
            self.config.encoder.belief_dim,
            self.config.prediction_slices,
            randomness.slices,
            users.device,
        )
        total = users.new_zeros(())
        for (start, end), (low, high) in zip(source.segments(), target.segments(), strict=True):
            crowd = Measure.uniform(users[start:end])
            for _ in range(stride):
                crowd = self.step(crowd, randomness.noise)
            total = total + sliced_wasserstein(crowd, target_users[low:high], directions)
        return total / source.num_windows
