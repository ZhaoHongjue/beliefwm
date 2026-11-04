"""BeliefWMv2: BeliefWMv1 plus a mass head that predicts how many people come.

BeliefWMv1 keeps every crowd's mass at one and so says nothing about how many
people post next window -- yet that is where news acts: on the corpora where
news and posts cover the same story, a surge of coverage brings a different,
larger crowd, while the stance shares barely move. BeliefWMv2 adds the
:class:`~beliefwm.module.mass.MassHead`, read off each source crowd's state, and
a fourth loss:

* **mass** -- squared error of the predicted change of log active users over the
  pair's first push.

The news, when given, reaches only the mass head; the push is the BeliefWMv1
push. Whether the news is given at all is decided outside the model, by the
gate in :mod:`beliefwm.news.volume`.
"""

from __future__ import annotations

from torch import Tensor

from beliefwm.loss.volume import log_volume_error
from beliefwm.model.batch import TransitionBatch
from beliefwm.model.belief_wm_v1 import BeliefWMv1
from beliefwm.model.config import BeliefWMv2Config
from beliefwm.module.mass import MassHead
from beliefwm.module.pooling import window_states


class BeliefWMv2(BeliefWMv1):
    """BeliefWMv1 with a mass head.

    Args:
        config: The model and loss configuration.
    """

    def __init__(self, config: BeliefWMv2Config | None = None) -> None:
        settings = config or BeliefWMv2Config()
        super().__init__(settings.base)
        self.settings = settings
        self.mass_head = MassHead(2 * settings.base.encoder.belief_dim, settings.action_dim)

    def mass_change(
        self, states: Tensor, log_users: Tensor, phase: Tensor, action: Tensor | None = None
    ) -> Tensor:
        """``(B,)`` predicted change of log active users (see :class:`MassHead`)."""
        change: Tensor = self.mass_head(states, log_users, phase, action)
        return change

    def _states(self, batch: TransitionBatch, users: Tensor) -> Tensor:
        """Each source window's crowd state, the mass head's main input.

        Computed before the prediction loss, as the original implementation did,
        so gradients reach the encoder in the same order.
        """
        source = batch.source
        return window_states(users, source.user_window, source.num_windows)

    def _mass(self, batch: TransitionBatch, states: Tensor) -> Tensor:
        """The weighted mass loss over each pair's first push.

        Raises:
            ValueError: If the batch carries no volumes.
        """
        volume = batch.volume
        if volume is None:
            raise ValueError("BeliefWMv2 needs the batch's volumes")
        predicted = self.mass_change(states, volume.log_users, volume.phase, volume.action)
        return self.settings.mass_weight * log_volume_error(predicted, volume.change)
