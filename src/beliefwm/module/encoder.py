"""The belief encoder: a post's frozen sentence embedding in, a belief vector out.

A belief vector has a few non-negative coordinates, so each dimension reads as
an *amount* of something a post carries rather than a direction. The network ends
in a ReLU so a coordinate can be exactly zero, which is the sparse form the
anti-collapse regularizer's rectified target asks for.

It is deliberately small: training sees at most a few thousand window
transitions, so capacity beyond one hidden layer would be spent fighting the
regularizer rather than learning dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn
from torch.nn import functional


@dataclass(frozen=True, slots=True)
class EncoderConfig:
    """Layer sizes of the belief encoder.

    Attributes:
        input_dim: Width of the frozen sentence embeddings (384 for MiniLM).
        hidden: Width of the hidden layer; 0 leaves it out (``Linear -> ReLU``).
        belief_dim: Dimensions of the belief vector (16 on texasgun, 24 on ruwar).
    """

    input_dim: int = 384
    hidden: int = 128
    belief_dim: int = 16


class BeliefEncoder(nn.Module):
    """``Linear -> BatchNorm -> GELU -> Linear -> ReLU``.

    The hidden layer is batch-normalised, as in LeJEPA's projector; with a ReLU
    output this matters doubly, because a dimension whose input goes negative on
    every post dies with no gradient to revive it. For the same reason the output
    bias starts at 0.1, so every dimension begins alive. Without a hidden layer
    the encoder is ``Linear -> ReLU``, a linear map of the embedding that can
    still be exactly zero.
    """

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        # Built before the first layer so that, under the same seed, the weights
        # are initialised exactly as in the original implementation.
        output = nn.Linear(config.hidden or config.input_dim, config.belief_dim)
        nn.init.constant_(output.bias, 0.1)
        self.net = (
            nn.Sequential(output)
            if not config.hidden
            else nn.Sequential(
                nn.Linear(config.input_dim, config.hidden),
                nn.BatchNorm1d(config.hidden),
                nn.GELU(),
                output,
            )
        )

    def forward(self, embeddings: Tensor) -> Tensor:
        """Map ``(P, input_dim)`` post embeddings to ``(P, belief_dim)`` beliefs."""
        hidden: Tensor = self.net(embeddings)
        return functional.relu(hidden)
