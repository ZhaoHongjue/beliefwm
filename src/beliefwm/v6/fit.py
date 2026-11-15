"""Training of BeliefWMv6: users for the person loss, runs of windows for the dynamics."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from beliefwm.reactions.sampling import EndorsementSampler
from beliefwm.v6.data import Corpus
from beliefwm.v6.model import BeliefWMv6, V6Config

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FitConfig:
    """How a BeliefWMv6 is trained.

    Attributes:
        steps: Number of updates.
        batch_users: Users per person batch.
        set_size: Items per half of a user.
        min_items: Retweets a user needs to be drawn by the person loss.
        runs: Runs of consecutive windows per dynamics batch.
        run_length: Windows of a run.
        burn_in: First windows of a run that only warm the predictor's state.
        horizons: The predictor is trained to forecast 1 to this many windows ahead.
        person_weight: Weight of the person loss; 0 leaves it out.
        dynamics_weight: Weight of the dynamics loss; 0 leaves it out.
        encoder_dynamics: Whether the dynamics loss reaches the encoder and the
            prototypes; otherwise it trains the predictor only.
        ordered_halves: The two halves of a user in the person loss are the
            earlier and the later half of their retweets, not a random split.
        min_users: Windows with fewer users are neither read nor scored.
        learning_rate: AdamW step size of the encoder and the prototypes.
        predictor_rate: AdamW step size of the predictor.
        weight_decay: AdamW weight decay.
        seed: Seed of the weights and the draws.
        log_every: Steps between two log lines.
    """

    steps: int = 3000
    batch_users: int = 1024
    set_size: int = 16
    min_items: int = 16
    runs: int = 4
    run_length: int = 24
    burn_in: int = 8
    horizons: int = 1
    person_weight: float = 1.0
    dynamics_weight: float = 1.0
    encoder_dynamics: bool = False
    ordered_halves: bool = False
    min_users: int = 50
    learning_rate: float = 1e-3
    predictor_rate: float = 1e-2
    weight_decay: float = 1e-4
    seed: int = 0
    log_every: int = 1000


def run_inputs(
    corpus: Corpus, starts: NDArray[np.int64], length: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Events of several runs of ``length`` consecutive windows, numbered for one pass.

    Returns:
        Event item ids, each event's slot (from zero over the whole batch) and
        each slot's window (``run * length + offset``), on the corpus device.
    """
    device = corpus.embeddings.device
    items, slots, windows = [], [], []
    offset = 0
    for run, start in enumerate(starts):
        low, high = int(corpus.window_events[start]), int(corpus.window_events[start + length])
        first, last = int(corpus.window_slots[start]), int(corpus.window_slots[start + length])
        items.append(corpus.event_item[low:high])
        slots.append(corpus.event_slot[low:high] - first + offset)
        windows.append(corpus.slot_window[first:last] - start + run * length)
        offset += last - first
    return (
        torch.from_numpy(np.concatenate(items)).to(device),
        torch.from_numpy(np.concatenate(slots)).to(device),
        torch.from_numpy(np.concatenate(windows)).to(device),
    )


def kl(goal: Tensor, predicted_log: Tensor) -> Tensor:
    """KL divergence of the predicted compositions from the goals, over the last axis."""
    return (goal * (goal.clamp_min(1e-9).log() - predicted_log)).sum(dim=-1)


def fit(
    corpus: Corpus,
    train_until: int,
    config: V6Config,
    settings: FitConfig,
    init: BeliefWMv6 | None = None,
) -> BeliefWMv6:
    """Train a BeliefWMv6 on the windows before ``train_until``.

    Args:
        corpus: The corpus.
        train_until: First window that is not seen: no event, retweet or target from it on.
        config: Shape of the model.
        settings: Training settings.
        init: A model to start from instead of fresh weights.
    """
    torch.manual_seed(settings.seed)
    device = corpus.embeddings.device
    model = init if init is not None else BeliefWMv6(config).to(device)
    rng = np.random.default_rng(settings.seed)
    users = torch.from_numpy(corpus.window_users().astype(np.float32)).to(device)
    span = settings.run_length + 1
    starts = np.arange(0, train_until - span + 1)
    sampler: EndorsementSampler | None = None
    if settings.person_weight:
        seen = corpus.retweet_window < train_until
        sampler = EndorsementSampler(
            corpus.retweet_user[seen],
            corpus.retweet_item[seen],
            num_users=corpus.num_users,
            min_items=settings.min_items,
            seed=settings.seed,
            event_time=corpus.retweet_window[seen] if settings.ordered_halves else None,
        )
    slow_ids = {id(parameter) for parameter in model.slow_encoder.parameters()}
    head_ids = {id(parameter) for parameter in model.predictor.parameters()}
    body = [p for p in model.parameters() if id(p) not in slow_ids | head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": body, "weight_decay": settings.weight_decay},
            # The predictor has a handful of parameters that travel far from zero.
            {
                "params": list(model.predictor.parameters()),
                "lr": settings.predictor_rate,
                "weight_decay": 0.0,
            },
        ],
        lr=settings.learning_rate,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings.steps)
    for step in range(settings.steps):
        person = torch.zeros((), device=device)
        if sampler is not None:
            context, target = sampler.sample(settings.batch_users, settings.set_size)
            if step % 2:
                context, target = target, context
            person = model.person_loss(
                corpus.embeddings[torch.from_numpy(context).to(device)].float(),
                corpus.embeddings[torch.from_numpy(target).to(device)].float(),
            )
        dynamics = torch.zeros((), device=device)
        if settings.dynamics_weight:
            batch = rng.choice(starts, size=settings.runs, replace=False)
            items, slot, slot_window = run_inputs(corpus, batch, span)
            embeddings = corpus.embeddings[items].float()
            count = settings.runs * span
            with torch.no_grad():
                goal = model.compositions(embeddings, slot, slot_window, count, slow=True)
                goal = goal.view(settings.runs, span, -1)
            if settings.encoder_dynamics:
                seen_share = model.compositions(embeddings, slot, slot_window, count)
                seen_share = seen_share.view(settings.runs, span, -1)
            else:
                seen_share = goal
            index = torch.from_numpy(batch[:, None] + np.arange(span)[None]).to(device)
            size = users[index]
            trusted = size >= settings.min_users
            states = model.predictor(seen_share[:, :-1], size[:, :-1], settings.min_users)
            total = torch.zeros((), device=device)
            for horizon in range(1, settings.horizons + 1):
                # the state after window t forecasts window t + horizon
                origin = slice(settings.burn_in, span - horizon)
                later = slice(settings.burn_in + horizon, span)
                weight = size[:, later] * trusted[:, later]
                ahead = model.predictor.ahead(states[:, origin], horizon)
                error = kl(goal[:, later], ahead)
                total = total + (weight * error).sum() / weight.sum().clamp_min(1.0)
            dynamics = total / settings.horizons
        loss = settings.person_weight * person + settings.dynamics_weight * dynamics
        optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        schedule.step()
        model.update_slow()
        if step % settings.log_every == 0 or step == settings.steps - 1:
            logger.info(
                "step %d/%d person=%.4f dynamics=%.5f",
                step,
                settings.steps,
                person.item(),
                dynamics.item(),
            )
    return model.eval()
