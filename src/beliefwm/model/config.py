"""Configuration of the BeliefWMv1 world model.

The defaults are the recipe that ran on texasgun: 16-dimensional beliefs, the
density predictor with a linear field, 256 slices for the prediction loss, and
user consistency at 0.3. On ruwar the recipe widened the beliefs to 24 and the
slices to 384.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig


@dataclass(frozen=True, slots=True)
class LossWeights:
    """How much each loss counts in the total.

    Attributes:
        prediction: Predicted crowd vs observed crowd.
        anticollapse: Beliefs' distribution vs the sparse target.
        user_consistency: One person's posts together, different people apart.
    """

    prediction: float = 1.0
    anticollapse: float = 1.0
    user_consistency: float = 0.3


@dataclass(frozen=True, slots=True)
class BeliefWMv1Config:
    """Everything that defines a BeliefWMv1 model and its losses.

    Attributes:
        encoder: Layer sizes of the belief encoder.
        predictor: Starting values of the predictor's terms.
        target: The anti-collapse target distribution and its slices.
        prediction_slices: Projection directions for the prediction loss.
        weights: Weights of the three losses.
    """

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    prediction_slices: int = 256
    weights: LossWeights = field(default_factory=LossWeights)


@dataclass(frozen=True, slots=True)
class BeliefWMv2Config:
    """BeliefWMv2: BeliefWMv1 plus a mass head that predicts how many people come.

    Attributes:
        base: The BeliefWMv1 part.
        mass_weight: Weight of the mass loss.
        action_dim: Width of the news action the mass head reads; 0 reads no news.
    """

    base: BeliefWMv1Config = field(default_factory=BeliefWMv1Config)
    mass_weight: float = 1.0
    action_dim: int = 0
