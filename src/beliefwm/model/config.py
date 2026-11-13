"""Configuration of the world models.

BeliefWMv1's defaults are the recipe that ran on texasgun: 16-dimensional
beliefs, the density predictor with a linear field, 256 slices for the
prediction loss, and user consistency at 0.3. On ruwar the recipe widened the
beliefs to 24 and the slices to 384. BeliefWMv3 and BeliefWMv4 keep the encoder,
the anti-collapse target and the slices, and replace the rest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from beliefwm.loss.anticollapse import TargetConfig
from beliefwm.module.encoder import EncoderConfig
from beliefwm.module.predictor import PredictorConfig
from beliefwm.module.prototypes import PrototypeConfig
from beliefwm.module.reweighting import ReweightingConfig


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


@dataclass(frozen=True, slots=True)
class BeliefWMv3Weights:
    """How much each BeliefWMv3 loss counts in the total.

    Attributes:
        prediction: Shape of the reweighted crowd vs the observed crowd.
        mass: Predicted vs observed change of log active users.
        anticollapse: Beliefs' distribution vs the sparse target.
    """

    prediction: float = 1.0
    mass: float = 1.0
    anticollapse: float = 1.0


@dataclass(frozen=True, slots=True)
class BeliefWMv3Config:
    """Everything that defines a BeliefWMv3 model and its losses.

    Attributes:
        encoder: Layer sizes of the belief encoder.
        predictor: Size of the reweighting network and the news it reads.
        target: The anti-collapse target distribution and its slices.
        prediction_slices: Projection directions for the prediction loss.
        weights: Weights of the three losses.
    """

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: ReweightingConfig = field(default_factory=ReweightingConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    prediction_slices: int = 256
    weights: BeliefWMv3Weights = field(default_factory=BeliefWMv3Weights)


@dataclass(frozen=True, slots=True)
class BeliefWMv4Weights:
    """How much each BeliefWMv4 loss counts in the total.

    Attributes:
        prediction: Shape of the predicted crowd vs the observed crowd.
        mass: Predicted vs observed change of log active users.
        anticollapse: Beliefs' distribution vs the sparse target.
        user_consistency: One person's posts together, different people apart;
            0 leaves the term out.
        stance: A linear readout of each author's belief vs the author's mean
            stance score; 0 leaves the term and the readout out. A diagnostic:
            it tells the encoder what to keep with labels.
    """

    prediction: float = 1.0
    mass: float = 1.0
    anticollapse: float = 1.0
    user_consistency: float = 0.0
    stance: float = 0.0


@dataclass(frozen=True, slots=True)
class BeliefWMv4Config:
    """Everything that defines a BeliefWMv4 model and its losses.

    Attributes:
        encoder: Layer sizes of the belief encoder.
        predictor: Number of prototypes and the news the predictor reads.
        target: The anti-collapse target distribution and its slices.
        prediction_slices: Projection directions for the prediction loss.
        weights: Weights of the losses.
    """

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PrototypeConfig = field(default_factory=PrototypeConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    prediction_slices: int = 256
    weights: BeliefWMv4Weights = field(default_factory=BeliefWMv4Weights)
