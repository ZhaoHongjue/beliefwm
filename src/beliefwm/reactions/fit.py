"""Training of the belief map on language-model embeddings."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional

from beliefwm.reactions.belief_map import BeliefMap, BeliefMapConfig
from beliefwm.reactions.sampling import EndorsementSampler

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FitConfig:
    """How the belief map is trained.

    Attributes:
        steps: Number of batches.
        batch_users: Users per batch.
        set_size: Items drawn for the context, and for the target, of each user.
        learning_rate: AdamW step size.
        weight_decay: AdamW weight decay.
        seed: Seed of the weights.
        device: Where to train.
        log_every: Steps between two log lines.
    """

    steps: int = 6000
    batch_users: int = 1024
    set_size: int = 6
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = "cpu"
    log_every: int = 500


def prepare_embeddings(embeddings: Tensor, center: Tensor) -> Tensor:
    """Centre the language-model embeddings and put them back on the unit sphere.

    Args:
        embeddings: ``(I, input_dim)`` embeddings.
        center: ``(input_dim,)`` mean of the training corpus' embeddings; texts
            embedded later (news, future tweets) must use the same one.
    """
    return functional.normalize(embeddings - center, dim=1)


def fit_belief_map(
    embeddings: Tensor, sampler: EndorsementSampler, config: BeliefMapConfig, fit: FitConfig
) -> BeliefMap:
    """Train a belief map.

    Args:
        embeddings: ``(I, input_dim)`` prepared embeddings of every item.
        sampler: Draws the context and target items of each batch.
        config: Shape of the map.
        fit: Training settings.

    Returns:
        The trained map, on the CPU and in evaluation mode.
    """
    torch.manual_seed(fit.seed)
    device = torch.device(fit.device)
    model = BeliefMap(config).to(device)
    embeddings = embeddings.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=fit.learning_rate, weight_decay=fit.weight_decay)
    for step in range(fit.steps):
        context, target = sampler.sample(fit.batch_users, fit.set_size)
        context_ids = torch.from_numpy(context).to(device)
        target_ids = torch.from_numpy(target).to(device)
        if step % 2:  # either half predicts the other
            context_ids, target_ids = target_ids, context_ids
        loss = model.loss(embeddings[context_ids], embeddings[target_ids])
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]  # torch leaves Tensor.backward untyped
        optimizer.step()
        model.update_target()
        if step % fit.log_every == 0 or step == fit.steps - 1:
            logger.info("step %d/%d prediction=%.4f", step, fit.steps, loss.item())
    return model.cpu().eval()
