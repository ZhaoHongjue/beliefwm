"""Training a BeliefWMv1 from scratch on chosen source windows.

Each epoch shuffles the training transitions and walks them in batches; each
batch draws one stride from the stride mix, pairs its source windows with the
windows that many steps later, and takes one AdamW step on the summed losses,
with gradient clipping and a cosine learning-rate schedule.

Four random streams make a run reproducible from its seed: the global torch
generator (initial weights and the predictor's diffusion noise), one numpy
stream for the shuffling and the strides, one for the anti-collapse target
samples, and one torch generator for every projection direction. They match the
original implementation's, so the same seed on the same data trains the same
model.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from beliefwm.model.belief_wm_v1 import BeliefWMv1, LossRandomness, LossTerms
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.train.config import TrainConfig
from beliefwm.train.windows import WindowIndex

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EpochLosses:
    """Mean weighted loss terms over one epoch's transitions.

    Attributes:
        prediction: Prediction loss.
        anticollapse: Anti-collapse loss.
        user_consistency: User-consistency loss.
    """

    prediction: float
    anticollapse: float
    user_consistency: float


@dataclass(slots=True)
class TrainResult:
    """A trained model and how its losses evolved.

    Attributes:
        model: The trained model, in eval mode.
        history: One entry per epoch.
    """

    model: BeliefWMv1
    history: list[EpochLosses] = field(default_factory=list)


def _sums(terms: LossTerms, weight: int, totals: NDArray[np.float64]) -> None:
    values = terms.values()
    totals += weight * np.array(
        [values["prediction"], values["anticollapse"], values["user_consistency"]]
    )


def train(
    model_config: BeliefWMv1Config,
    index: WindowIndex,
    steps: NDArray[np.int64],
    config: TrainConfig,
) -> TrainResult:
    """Train a new model on transitions out of ``steps``.

    Args:
        model_config: The model to build.
        index: The dataset's windows.
        steps: Source windows the model may train from (a subset of
            :meth:`WindowIndex.steps`); with a stride of ``k`` only sources whose
            next ``k`` steps are all in ``steps`` are used.
        config: The training settings.

    Returns:
        The trained model and its per-epoch losses.

    Raises:
        ValueError: If the stride mix is empty or not positive, or no source
            supports the largest stride.
    """
    strides = config.stride_mix
    if not strides or min(strides) < 1:
        raise ValueError(f"stride_mix needs positive strides, got {strides}")
    chains = index.chain_starts(steps, max(strides))
    if chains.size == 0:
        raise ValueError(f"no source among {steps.size} steps supports stride {max(strides)}")

    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    order_rng = np.random.default_rng(config.seed)
    randomness = LossRandomness(
        slices=torch.Generator().manual_seed(config.seed + 2),
        target=np.random.default_rng(config.seed + 1),
    )
    model = BeliefWMv1(model_config).to(device)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": parameters, "weight_decay": config.weight_decay}], lr=config.lr
    )
    batches = max(1, math.ceil(chains.size / config.batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs * batches, eta_min=config.lr * config.min_lr_fraction
    )
    logger.info("Training on %d source windows (%d batches per epoch)", chains.size, batches)

    result = TrainResult(model)
    for epoch in range(config.epochs):
        model.train()
        shuffled = chains[order_rng.permutation(chains.size)]
        totals = np.zeros(3)
        for start in range(0, chains.size, config.batch_size):
            sources = shuffled[start : start + config.batch_size]
            # A single-entry mix draws nothing, keeping the stream unchanged.
            stride = (
                strides[int(order_rng.integers(len(strides)))] if len(strides) > 1 else strides[0]
            )
            terms = model.loss(index.transitions(sources, stride, device), randomness)
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(terms.total)
            torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
            optimizer.step()
            scheduler.step()
            _sums(terms, sources.size, totals)
        mean = totals / chains.size
        result.history.append(EpochLosses(*(float(value) for value in mean)))
        if (epoch + 1) % max(1, config.epochs // 10) == 0:
            logger.info(
                "epoch %d/%d prediction=%.4f anticollapse=%.4f user_consistency=%.4f",
                epoch + 1,
                config.epochs,
                *mean,
            )
    model.eval()
    return result
