"""Training a BeliefWMv1 or BeliefWMv2 from scratch on chosen source windows.

Each epoch shuffles the training transitions and walks them in batches; each
batch draws one stride from the stride mix, pairs its source windows with the
windows that many steps later, and takes one AdamW step on the summed losses,
with gradient clipping and a cosine learning-rate schedule. A BeliefWMv2 batch
also carries each pair's active users, calendar phase and (optionally) news
action for the mass head.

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
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from numpy.typing import NDArray

from beliefwm.model.batch import VolumeBatch
from beliefwm.model.belief_wm_v1 import BeliefWMv1, LossRandomness, LossTerms
from beliefwm.model.belief_wm_v2 import BeliefWMv2
from beliefwm.model.config import BeliefWMv1Config, BeliefWMv2Config
from beliefwm.news.volume import calendar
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
        mass: Mass loss (BeliefWMv2 only).
    """

    prediction: float
    anticollapse: float
    user_consistency: float
    mass: float | None = None


@dataclass(slots=True)
class TrainResult:
    """A trained model and how its losses evolved.

    Attributes:
        model: The trained model, in eval mode.
        history: One entry per epoch.
    """

    model: BeliefWMv1
    history: list[EpochLosses] = field(default_factory=list)


_TERMS = ("prediction", "anticollapse", "user_consistency", "mass")


def _sums(terms: LossTerms, weight: int, totals: NDArray[np.float64]) -> None:
    values = terms.values()
    totals += weight * np.array([values.get(name, 0.0) for name in _TERMS])


def _log_users(index: WindowIndex) -> NDArray[np.float64]:
    return np.log(index.users_per_window.astype(np.float64))


def volume_batch(
    index: WindowIndex,
    sources: NDArray[np.int64],
    stride: int,
    actions: NDArray[np.float32] | None,
    device: torch.device | str,
) -> VolumeBatch:
    """The mass head's inputs and target for pairs ``sources -> sources + stride``.

    The action is the one acting on each source's first push.
    """
    log_users = _log_users(index)
    targets = sources + stride
    return VolumeBatch(
        log_users=torch.tensor(log_users[sources], dtype=torch.float32, device=device),
        change=torch.tensor(
            log_users[targets] - log_users[sources], dtype=torch.float32, device=device
        ),
        phase=torch.tensor(calendar(index.starts[targets]), dtype=torch.float32, device=device),
        action=None if actions is None else torch.from_numpy(actions[sources]).to(device),
    )


def build_model(
    model_config: BeliefWMv1Config | BeliefWMv2Config, actions: NDArray[np.float32] | None
) -> BeliefWMv1:
    """A new model of the configuration's kind.

    Raises:
        ValueError: If actions are given to a model that reads none, or the
            widths disagree.
    """
    if isinstance(model_config, BeliefWMv1Config):
        if actions is not None:
            raise ValueError("BeliefWMv1 reads no actions")
        return BeliefWMv1(model_config)
    width = 0 if actions is None else int(actions.shape[1])
    if width != model_config.action_dim:
        raise ValueError(f"the model reads {model_config.action_dim} action values, got {width}")
    return BeliefWMv2(model_config)


def train(
    model_config: BeliefWMv1Config | BeliefWMv2Config,
    index: WindowIndex,
    steps: NDArray[np.int64],
    config: TrainConfig,
    *,
    actions: NDArray[np.float32] | None = None,
) -> TrainResult:
    """Train a new model on transitions out of ``steps``.

    Args:
        model_config: The model to build; a :class:`BeliefWMv2Config` builds a
            BeliefWMv2.
        index: The dataset's windows.
        steps: Source windows the model may train from (a subset of
            :meth:`WindowIndex.steps`); with a stride of ``k`` only sources whose
            next ``k`` steps are all in ``steps`` are used.
        config: The training settings.
        actions: ``(K, A)`` news action of every transition, for a BeliefWMv2
            whose mass head reads news.

    Returns:
        The trained model and its per-epoch losses.

    Raises:
        ValueError: If the stride mix is empty or not positive, no source
            supports the largest stride, or the actions do not fit the model.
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
    model = build_model(model_config, actions).to(device)
    has_mass = isinstance(model, BeliefWMv2)
    if isinstance(model, BeliefWMv2):
        model.mass_head.set_center(float(_log_users(index)[steps].mean()))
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
        totals = np.zeros(len(_TERMS))
        for start in range(0, chains.size, config.batch_size):
            sources = shuffled[start : start + config.batch_size]
            # A single-entry mix draws nothing, keeping the stream unchanged.
            stride = (
                strides[int(order_rng.integers(len(strides)))] if len(strides) > 1 else strides[0]
            )
            batch = index.transitions(sources, stride, device)
            if has_mass:
                batch = replace(batch, volume=volume_batch(index, sources, stride, actions, device))
            terms = model.loss(batch, randomness)
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(terms.total)
            torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
            optimizer.step()
            scheduler.step()
            _sums(terms, sources.size, totals)
        mean = totals / chains.size
        result.history.append(
            EpochLosses(
                float(mean[0]),
                float(mean[1]),
                float(mean[2]),
                float(mean[3]) if has_mass else None,
            )
        )
        if (epoch + 1) % max(1, config.epochs // 10) == 0:
            logger.info(
                "epoch %d/%d prediction=%.4f anticollapse=%.4f user_consistency=%.4f%s",
                epoch + 1,
                config.epochs,
                *mean[:3],
                f" mass={mean[3]:.4f}" if has_mass else "",
            )
    model.eval()
    return result
