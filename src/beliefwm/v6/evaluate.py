"""Readings of a trained BeliefWMv6: positions, compositions, and the scores of both."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional

from beliefwm.v6.data import Corpus
from beliefwm.v6.model import BeliefWMv6, centred_log, segment_mean

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Reading:
    """A trained model applied to the whole corpus.

    Attributes:
        item_beliefs: ``(I, D)`` belief of every item.
        slot_beliefs: ``(S, D)`` mean belief of every slot.
        slot_assignment: ``(S, K)`` soft assignment of every slot.
        composition: ``(T, K)`` composition of every window (uniform for empty ones).
    """

    item_beliefs: Tensor
    slot_beliefs: Tensor
    slot_assignment: Tensor
    composition: Array


@torch.no_grad()
def read(model: BeliefWMv6, corpus: Corpus) -> Reading:
    """Apply the encoder and the prototypes to every item, slot and window."""
    device = corpus.embeddings.device
    blocks = [
        model.beliefs(corpus.embeddings[low : low + 65536].float())
        for low in range(0, corpus.embeddings.shape[0], 65536)
    ]
    items = torch.cat(blocks)
    slot = torch.from_numpy(corpus.event_slot).to(device)
    event_item = torch.from_numpy(corpus.event_item).to(device)
    slots = segment_mean(items[event_item], slot, corpus.slot_user.shape[0])
    assignment = functional.softmax(model.scores(slots), dim=1)
    windows = torch.from_numpy(corpus.slot_window).to(device)
    composition = segment_mean(assignment, windows, corpus.num_windows)
    empty = torch.from_numpy(corpus.window_users() == 0).to(device)
    composition[empty] = 1.0 / assignment.shape[1]
    return Reading(items, slots, assignment, composition.double().cpu().numpy())


def ridge_r2(features: Array, values: Array, *, folds: int = 5, strength: float = 1.0) -> float:
    """Cross-validated R2 of a ridge regression of ``values`` on standardised ``features``."""
    order = np.random.default_rng(0).permutation(features.shape[0])
    predicted = np.zeros_like(values)
    for fold in range(folds):
        held = order[fold::folds]
        train = np.setdiff1d(order, held)
        mean, spread = features[train].mean(0), features[train].std(0) + 1e-9
        x = (features[train] - mean) / spread
        centre = values[train].mean()
        weights = np.linalg.solve(
            x.T @ x + strength * np.eye(x.shape[1]), x.T @ (values[train] - centre)
        )
        predicted[held] = ((features[held] - mean) / spread) @ weights + centre
    return float(1 - ((values - predicted) ** 2).sum() / ((values - values.mean()) ** 2).sum())


def graph_embedding(
    user: NDArray[np.int64], column: NDArray[np.int64], width: int
) -> tuple[NDArray[np.int64], Array]:
    """Users placed by whom or what they retweeted, without any text.

    The spectral embedding of the bipartite retweet graph: the leading singular
    vectors of the degree-normalised user-by-column matrix (columns are items
    or their authors), which is what graph methods of stance detection start from.

    Args:
        user: User of every retweet.
        column: Item, or author, of every retweet.
        width: Number of dimensions.

    Returns:
        The users with a retweet, and their ``(U, width)`` embedding.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import svds

    user, column = user[column >= 0], column[column >= 0]  # an unknown author is -1
    # a user with one retweet, or an item one user retweeted, says nothing about the graph
    for _ in range(3):
        keep = (np.bincount(user)[user] >= 4) & (np.bincount(column)[column] >= 2)
        user, column = user[keep], column[keep]
    # every separate piece of the graph has a singular value of one: keep the largest piece
    users, row = np.unique(user, return_inverse=True)
    _, col = np.unique(column, return_inverse=True)
    nodes = users.size + int(col.max()) + 1
    links = coo_matrix((np.ones(row.size), (row, users.size + col)), shape=(nodes, nodes))
    _, piece = connected_components(links.tocsr() + links.T.tocsr(), directed=False)
    inside = piece[row] == np.bincount(piece[row]).argmax()
    user, column = user[inside], column[inside]
    users, row = np.unique(user, return_inverse=True)
    _, col = np.unique(column, return_inverse=True)
    matrix = coo_matrix((np.ones(row.size), (row, col))).tocsr()
    matrix.data[:] = 1.0
    out = np.asarray(matrix.sum(1)).ravel()
    into = np.asarray(matrix.sum(0)).ravel()
    matrix = matrix.multiply(1 / np.sqrt(out)[:, None]).multiply(1 / np.sqrt(into)[None, :]).tocsr()
    left, strength, _ = svds(matrix, k=min(width + 1, min(matrix.shape) - 1), random_state=0)
    left = left[:, np.argsort(-strength)[1:]] / np.sqrt(out)[:, None]  # the first is the degree
    return users, left / np.clip(np.linalg.norm(left, axis=1, keepdims=True), 1e-12, None)


def user_table(
    corpus: Corpus, slot_values: Array, windows: tuple[int, int], *, min_scored: int = 5
) -> tuple[NDArray[np.int64], Array, Array]:
    """Users with enough scored items in a period, their mean of a user-day value and mean stance.

    Args:
        corpus: The corpus.
        slot_values: ``(S, D)`` a value of every slot (its mean is taken over events).
        windows: ``[first, last)`` windows of the period.
        min_scored: Scored events a user needs in the period.

    Returns:
        User indices, ``(U, D)`` mean values weighted by events, ``(U,)`` mean stance.
    """
    event_window = corpus.slot_window[corpus.event_slot]
    inside = (event_window >= windows[0]) & (event_window < windows[1])
    user = corpus.slot_user[corpus.event_slot][inside]
    scores = corpus.stance[corpus.event_item][inside]
    values = slot_values[corpus.event_slot[inside]]
    scored = ~np.isnan(scores)
    count = np.bincount(user[scored], minlength=corpus.num_users)
    events = np.bincount(user, minlength=corpus.num_users)
    keep = np.flatnonzero(count >= min_scored)
    stance = np.bincount(user[scored], weights=scores[scored], minlength=corpus.num_users)
    total = np.zeros((corpus.num_users, values.shape[1]))
    np.add.at(total, user, values)
    return keep, total[keep] / events[keep, None], stance[keep] / count[keep]


def eta_squared(labels: NDArray[np.int64], values: Array) -> float:
    """Share of the variance of ``values`` between the groups of ``labels``."""
    grand = values.mean()
    between = 0.0
    for label in np.unique(labels):
        group = values[labels == label]
        between += group.size * (group.mean() - grand) ** 2
    return float(between / ((values - grand) ** 2).sum())


def mutual_information(a: NDArray[np.int64], b: NDArray[np.int64]) -> float:
    """Normalised mutual information of two labelings (by the mean of the entropies)."""
    table = np.zeros((int(a.max()) + 1, int(b.max()) + 1))
    np.add.at(table, (a, b), 1.0)
    joint = table / table.sum()
    pa, pb = joint.sum(1), joint.sum(0)
    nonzero = joint > 0
    info = (joint[nonzero] * np.log(joint[nonzero] / np.outer(pa, pb)[nonzero])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(2 * info / (ha + hb))


def kl_rows(goal: Array, predicted: Array) -> Array:
    """``(B,)`` KL divergence of each predicted composition from its goal."""
    goal = np.clip(goal, 1e-9, None)
    predicted = np.clip(predicted, 1e-9, None)
    out: Array = (goal * (np.log(goal) - np.log(predicted))).sum(axis=1)
    return out


def sliced_wasserstein_rows(
    goal: Array, predicted: Array, atoms: Array, *, directions: int = 256, seed: int = 0
) -> Array:
    """``(B,)`` sliced Wasserstein-1 distance of two compositions placed on the prototypes.

    A composition is a distribution with mass ``share[k]`` at ``atoms[k]``. On
    a line the Wasserstein-1 distance of two such distributions is the area
    between their cumulative shares, which is exact; it is averaged over
    random directions. Unlike the KL divergence it counts mass moved between
    two prototypes that lie close as a small error.

    Args:
        goal: ``(B, K)`` compositions that came.
        predicted: ``(B, K)`` forecasts.
        atoms: ``(K, D)`` where the prototypes lie.
        directions: Random directions.
        seed: Seed of the directions.
    """
    lines = np.random.default_rng(seed).normal(size=(directions, atoms.shape[1]))
    lines /= np.linalg.norm(lines, axis=1, keepdims=True)
    position = lines @ atoms.T
    order = np.argsort(position, axis=1)
    gaps = np.diff(np.take_along_axis(position, order, axis=1), axis=1)
    surplus = np.cumsum((goal - predicted)[:, order], axis=2)[:, :, :-1]
    out: Array = (np.abs(surplus) * gaps[None]).sum(axis=2).mean(axis=1)
    return out


def mmd_rows(goal: Array, predicted: Array, atoms: Array) -> Array:
    """``(B,)`` maximum mean discrepancy of two compositions placed on the prototypes.

    Gaussian kernel whose width is the median distance between two prototypes;
    exact, since both distributions sit on the same ``K`` points.
    """
    distance = np.linalg.norm(atoms[:, None] - atoms[None], axis=2)
    width = np.median(distance[np.triu_indices(atoms.shape[0], 1)])
    kernel = np.exp(-(distance**2) / (2 * width**2))
    gap = goal - predicted
    out: Array = np.sqrt(np.clip(np.einsum("bk,kl,bl->b", gap, kernel, gap), 0.0, None))
    return out


@torch.no_grad()
def states(
    model: BeliefWMv6, composition: Array, users: NDArray[np.int64], min_users: int
) -> Tensor:
    """``(T, K)`` the predictor's state after every window of the series."""
    device = model.prototypes.device
    share = torch.from_numpy(composition).float().to(device)[None]
    size = torch.from_numpy(users.astype(np.float32)).to(device)[None]
    out: Tensor = model.predictor(share, size, min_users)[0]
    return out


@torch.no_grad()
def forecast(
    model: BeliefWMv6, composition: Array, users: NDArray[np.int64], min_users: int
) -> Array:
    """``(T - 1, K)`` the model's forecast of every window after the first."""
    state = states(model, composition, users, min_users)
    out: Array = model.predictor.ahead(state[:-1], 1).exp().double().cpu().numpy()
    return out


@torch.no_grad()
def forecast_days(
    model: BeliefWMv6,
    composition: Array,
    users: NDArray[np.int64],
    min_users: int,
    volume_profile: Array,
) -> Array:
    """``(days - 1, K)`` forecast of each whole next day, made at the end of the day before.

    The predictor reads every window up to the end of day ``d``; its state then
    decays through the windows of day ``d + 1`` without being updated, and the
    day's composition is the windows' forecasts weighted by the usual share of
    the day's users in each window.

    Args:
        model: The trained model.
        composition: ``(T, K)`` window compositions.
        users: ``(T,)`` users of every window.
        min_users: Windows with fewer users are not read.
        volume_profile: ``(per_day,)`` usual share of a day's users in each window.
    """
    per_day = volume_profile.shape[0]
    state = states(model, composition, users, min_users)[per_day - 1 :: per_day][:-1]
    weights = torch.from_numpy(volume_profile).float().to(state.device)
    total = torch.zeros_like(state)
    for hour in range(per_day):
        total = total + weights[hour] * model.predictor.ahead(state, hour + 1).exp()
    out: Array = total.double().cpu().numpy()
    return out


@torch.no_grad()
def forecast_z(
    model: BeliefWMv6,
    composition: Array,
    users: NDArray[np.int64],
    min_users: int,
    volume_profile: Array,
) -> tuple[Array, Array]:
    """Errors of the Kalman forecasts in units of the standard deviation the model states.

    A forecast with honest uncertainty has z-scores of unit spread, half of
    them inside +-0.67 and nine in ten inside +-1.64.

    Args:
        model: A trained model with the Kalman gain.
        composition: ``(T, K)`` window compositions.
        users: ``(T,)`` users of every window.
        min_users: Windows with fewer users are not read.
        volume_profile: ``(per_day,)`` usual share of a day's users in each window.

    Returns:
        ``(T - 1, K)`` z-scores of every window from the window before, and
        ``(days - 1, K)`` z-scores of every whole day from the end of the day
        before (the day's clr coordinates are taken as the volume-weighted mean
        of its windows' states plus the reading noise of the day's users).
    """
    predictor = model.predictor
    device = model.prototypes.device
    share = torch.from_numpy(composition).float().to(device)
    size = torch.from_numpy(users.astype(np.float32)).to(device)
    state, spread = predictor.filter(share[None], size[None], min_users)
    state, spread = state[0], spread[0]
    decay, noise = predictor.decay, predictor.noise
    observed = centred_log(share) - predictor.usual
    variance = predictor.spread_ahead(spread[:-1]) + noise / size[1:].clamp_min(1.0)
    window = (observed[1:] - decay * state[:-1]) / variance.sqrt()[:, None]

    per_day = volume_profile.shape[0]
    days = composition.shape[0] // per_day
    weights = torch.from_numpy(volume_profile).float().to(device)
    last = torch.arange(per_day - 1, (days - 1) * per_day, per_day, device=device)
    hours = torch.arange(1, per_day + 1, device=device)
    at_hour = torch.stack([predictor.spread_ahead(spread[last], int(h)) for h in hours])
    lag = (hours[:, None] - hours[None]).abs()
    first = torch.minimum(hours[:, None], hours[None]) - 1
    covariance = decay ** lag[:, :, None] * at_hour[first]
    state_variance = torch.einsum("a,b,abd->d", weights, weights, covariance)
    mean = (weights * decay**hours).sum() * state[last]
    day_size = size[: days * per_day].view(days, per_day)
    day_share = (share[: days * per_day].view(days, per_day, -1) * day_size[:, :, None]).sum(1)
    day_share = day_share / day_size.sum(1).clamp_min(1.0)[:, None]
    day_noise = noise / day_size.sum(1)[1:].clamp_min(1.0)
    day = (centred_log(day_share[1:]) - predictor.usual - mean) / (
        state_variance + day_noise
    ).sqrt()[:, None]
    return window.double().cpu().numpy(), day.double().cpu().numpy()


@torch.no_grad()
def news_composition(
    model: BeliefWMv6,
    corpus: Corpus,
    embeddings: Tensor,
    day: NDArray[np.int64],
    weight: Array,
    days: int,
) -> Array:
    """``(days, K)`` each day's news as the encoder reads it, in centred log-ratio coordinates.

    Every article goes through the same preparation, encoder and prototypes as
    a tweet; a day's news composition is the weighted mean assignment of its
    articles (half an average article is added, so a day without news reads as
    the average news).

    Args:
        model: The trained model.
        corpus: The corpus the model was trained on (for the embedding centre).
        embeddings: ``(A, input_dim)`` raw language-model embeddings of the articles.
        day: ``(A,)`` day of every article; articles outside ``[0, days)`` are dropped.
        weight: ``(A,)`` weight of every article (its number of copies).
        days: Number of days.
    """
    device = model.prototypes.device
    prepared = functional.normalize(embeddings.to(device).float() - corpus.center, dim=1)
    soft = functional.softmax(model.scores(model.beliefs(prepared)), dim=1)
    assignment: Array = soft.double().cpu().numpy()
    inside = (day >= 0) & (day < days)
    total = np.zeros((days, assignment.shape[1]))
    np.add.at(total, day[inside], assignment[inside] * weight[inside, None])
    count = np.bincount(day[inside], weights=weight[inside], minlength=days)
    share = (total + 0.5 * assignment.mean(axis=0)) / (count[:, None] + 0.5)
    log = np.log(np.clip(share, 1e-9, None))
    out: Array = log - log.mean(axis=1, keepdims=True)
    return out


def news_tilt(
    forecast_clr: Array,
    observed_clr: Array,
    news: Array,
    train: NDArray[np.int64],
    weight: Array,
) -> tuple[Array, float]:
    """Forecasts tilted toward the target day's news: ``forecast + gain * news``.

    One number is fitted, by weighted least squares on the training days: how
    far the crowd's composition follows the composition of the day's news.

    Args:
        forecast_clr: ``(D - 1, K)`` forecasts of days ``1 ..`` without news (clr).
        observed_clr: ``(D - 1, K)`` what came (clr).
        news: ``(D - 1, K)`` the target days' news (clr, centred on the training days).
        train: Rows to fit the gain on.
        weight: ``(D - 1,)`` weight of every row.

    Returns:
        The tilted forecasts (clr) and the gain.
    """
    scale = weight[train][:, None]
    residual = observed_clr[train] - forecast_clr[train]
    gain = float((news[train] * residual * scale).sum() / (news[train] ** 2 * scale).sum())
    return forecast_clr + gain * news, gain
