"""Person losses without prototypes, on the same two halves of a user's retweets.

BeliefWMv6 reads a person through prototypes: half of a user's retweets
predicts the balanced prototype assignment of the other half. Here the same
two halves train the same encoder with other self-supervised losses, none of
which has prototypes:

* ``"infonce"`` -- contrastive: the two halves of a user are a positive pair,
  the other users of the batch are the negatives.
* ``"jepa"`` -- a small predictor maps one half to the other half as a slowly
  moving copy of the encoder reads it (stop-gradient; cosine error). Nothing
  else keeps the beliefs apart.
* ``"reg"`` -- LeJEPA / LeVJEPA style: the two halves are pulled together
  directly (no slow copy, no stop-gradient, no predictor) and a regulariser on
  the distribution of the batch prevents collapse: ``"rdmreg"`` (a sparse
  non-negative target, Rectified LpJEPA) or ``"sigreg"`` (an isotropic
  Gaussian, LeJEPA).

A half's belief is the encoder's output averaged over its items. With RDMReg it
is rectified *after* the average: the mean of sixteen rectified items is almost
never zero, so rectifying the items could not reach a sparse target.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional

from beliefwm.loss.anticollapse import TargetConfig, rdmreg
from beliefwm.loss.sigreg import sigreg
from beliefwm.reactions.sampling import EndorsementSampler
from beliefwm.v6.data import Corpus

logger = logging.getLogger(__name__)

LOSSES = ("infonce", "jepa", "reg")
REGULARISERS = ("rdmreg", "sigreg")


@dataclass(frozen=True, slots=True)
class SelfSupConfig:
    """Shape and loss of a prototype-free person model.

    Attributes:
        input_dim: Width of the language model's embedding.
        belief_dim: Width of a belief.
        hidden: Hidden width of the encoder; 0 is the linear encoder.
        input_scale: The unit-length embeddings are multiplied by it before the
            encoder. A coordinate of a unit vector in 1024 dimensions is about
            1/32, so a linear map needs very large weights to give beliefs of
            unit variance, which the regularisers ask for; 0 means
            ``sqrt(input_dim)``.
        loss: ``"infonce"``, ``"jepa"`` or ``"reg"``.
        regulariser: ``"rdmreg"`` or ``"sigreg"`` (the ``"reg"`` loss only).
        reg_weight: Weight of the regulariser against the invariance term.
        rectify: Whether a belief is rectified after pooling; ``None`` means
            exactly when the regulariser is RDMReg.
        temperature: Temperature of the contrastive loss.
        momentum: Share of the slow encoder kept at every update (``"jepa"``).
        predictor_hidden: Hidden width of the JEPA predictor.
        projector_hidden: Hidden width of a projector between the belief and the
            contrastive or regularised loss (as in SimCLR and LeVJEPA); 0 puts
            the loss on the belief itself.
        shape: ``p`` of RDMReg's target; 1 is Laplace, 2 is Gaussian.
        mean_shift: Location of RDMReg's target before rectification.
        num_slices: Projection directions of the regulariser.
        steps: Number of updates.
        batch_users: Users per batch.
        set_size: Items per half of a user.
        min_items: Retweets a user needs to be drawn.
        learning_rate: AdamW step size.
        weight_decay: AdamW weight decay.
        seed: Seed of the weights and the draws.
    """

    input_dim: int
    belief_dim: int = 16
    hidden: int = 0
    input_scale: float = 0.0
    loss: str = "reg"
    regulariser: str = "rdmreg"
    reg_weight: float = 1.0
    rectify: bool | None = None
    temperature: float = 0.1
    momentum: float = 0.99
    predictor_hidden: int = 64
    projector_hidden: int = 0
    shape: float = 1.0
    mean_shift: float = 0.0
    num_slices: int = 256
    steps: int = 6000
    batch_users: int = 1024
    set_size: int = 16
    min_items: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise ValueError(f"unknown loss {self.loss!r}")
        if self.regulariser not in REGULARISERS:
            raise ValueError(f"unknown regulariser {self.regulariser!r}")

    @property
    def rectified(self) -> bool:
        """Whether beliefs are rectified after pooling."""
        if self.rectify is not None:
            return self.rectify
        return self.loss == "reg" and self.regulariser == "rdmreg"


class PersonEncoder(nn.Module):
    """The belief encoder and, for the JEPA loss, its slow copy and predictor."""

    def __init__(self, config: SelfSupConfig) -> None:
        super().__init__()
        self.config = config
        if config.hidden:
            self.encoder: nn.Module = nn.Sequential(
                nn.Linear(config.input_dim, config.hidden),
                nn.GELU(),
                nn.Linear(config.hidden, config.belief_dim),
            )
        else:
            self.encoder = nn.Linear(config.input_dim, config.belief_dim)
        self.slow_encoder = copy.deepcopy(self.encoder)
        for parameter in self.slow_encoder.parameters():
            parameter.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(config.belief_dim, config.predictor_hidden),
            nn.GELU(),
            nn.Linear(config.predictor_hidden, config.belief_dim),
        )

        self.projector: nn.Module = nn.Identity()
        if config.projector_hidden:
            self.projector = nn.Sequential(
                nn.Linear(config.belief_dim, config.projector_hidden),
                nn.GELU(),
                nn.Linear(config.projector_hidden, config.belief_dim),
            )

    def project(self, beliefs: Tensor) -> Tensor:
        """What the loss reads of a belief: the belief, or its projection."""
        out: Tensor = self.projector(beliefs)
        if self.config.projector_hidden and self.config.rectified:
            out = functional.relu(out)
        return out

    def raw(self, embeddings: Tensor, *, slow: bool = False) -> Tensor:
        """The encoder's output for items, before pooling and rectification."""
        scale = self.config.input_scale or self.config.input_dim**0.5
        out: Tensor = (self.slow_encoder if slow else self.encoder)(embeddings * scale)
        return out

    def finish(self, pooled: Tensor) -> Tensor:
        """A belief from pooled encoder outputs: rectified if the model is."""
        return functional.relu(pooled) if self.config.rectified else pooled

    def set_belief(self, embeddings: Tensor, *, slow: bool = False) -> Tensor:
        """``(B, D)`` beliefs of ``(B, S, input_dim)`` sets of items."""
        return self.finish(self.raw(embeddings, slow=slow).mean(dim=1))

    def loss(
        self, first: Tensor, second: Tensor, generator: torch.Generator, rng: np.random.Generator
    ) -> dict[str, Tensor]:
        """The person loss of the two halves and its parts.

        Args:
            first: ``(B, S, input_dim)`` embeddings of one half of each user.
            second: The other half of the same users.
            generator: CPU generator of the regulariser's directions.
            rng: Generator of RDMReg's target sample.

        Returns:
            ``"loss"`` and the terms it is made of.
        """
        config = self.config
        a, b = self.set_belief(first), self.set_belief(second)
        if config.loss != "jepa":
            a, b = self.project(a), self.project(b)
        if config.loss == "infonce":
            logits = (
                functional.normalize(a, dim=1) @ functional.normalize(b, dim=1).T
            ) / config.temperature
            label = torch.arange(a.shape[0], device=a.device)
            loss = 0.5 * (
                functional.cross_entropy(logits, label) + functional.cross_entropy(logits.T, label)
            )
            return {"loss": loss}
        if config.loss == "jepa":
            with torch.no_grad():
                goal_a, goal_b = (
                    self.set_belief(first, slow=True),
                    self.set_belief(second, slow=True),
                )
            loss = 0.5 * (
                (1.0 - functional.cosine_similarity(self.predictor(a), goal_b, dim=1)).mean()
                + (1.0 - functional.cosine_similarity(self.predictor(b), goal_a, dim=1)).mean()
            )
            return {"loss": loss}
        invariance = ((a - b) ** 2).mean()
        if config.regulariser == "rdmreg":
            target = TargetConfig(config.shape, config.mean_shift, config.num_slices)
            spread = rdmreg(a, target, generator, rng) + rdmreg(b, target, generator, rng)
        else:
            spread = sigreg(a, generator, num_slices=config.num_slices) + sigreg(
                b, generator, num_slices=config.num_slices
            )
        spread = 0.5 * spread
        return {
            "loss": invariance + config.reg_weight * spread,
            "invariance": invariance,
            "regulariser": spread,
        }

    @torch.no_grad()
    def update_slow(self) -> None:
        """Move the slow encoder a step toward the encoder."""
        momentum = self.config.momentum
        pairs = zip(self.slow_encoder.parameters(), self.encoder.parameters(), strict=True)
        for slow, fast in pairs:
            slow.mul_(momentum).add_(fast, alpha=1.0 - momentum)


def fit_person(corpus: Corpus, train_until: int, config: SelfSupConfig) -> PersonEncoder:
    """Train a prototype-free person model on the retweets before ``train_until``.

    Same users, halves, batch, optimiser and schedule as the person loss of
    BeliefWMv6 (:func:`beliefwm.v6.fit.fit`).
    """
    torch.manual_seed(config.seed)
    device = corpus.embeddings.device
    model = PersonEncoder(config).to(device)
    seen = corpus.retweet_window < train_until
    sampler = EndorsementSampler(
        corpus.retweet_user[seen],
        corpus.retweet_item[seen],
        num_users=corpus.num_users,
        min_items=config.min_items,
        seed=config.seed,
    )
    generator = torch.Generator().manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    trained = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trained, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.steps)
    for step in range(config.steps):
        first, second = sampler.sample(config.batch_users, config.set_size)
        parts = model.loss(
            corpus.embeddings[torch.from_numpy(first).to(device)].float(),
            corpus.embeddings[torch.from_numpy(second).to(device)].float(),
            generator,
            rng,
        )
        optimizer.zero_grad()
        parts["loss"].backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        schedule.step()
        model.update_slow()
        if step % 1000 == 0 or step == config.steps - 1:
            terms = " ".join(f"{name}={value.item():.4f}" for name, value in parts.items())
            logger.info("step %d/%d %s", step, config.steps, terms)
    return model.eval()
