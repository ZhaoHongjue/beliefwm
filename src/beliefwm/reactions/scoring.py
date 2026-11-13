"""Checks of a belief map against labels it never saw: what a point's neighbours say."""

from __future__ import annotations

import torch
from torch import Tensor


def _neighbour_mean(
    points: Tensor, values: Tensor, neighbours: int, folds: int, seed: int
) -> Tensor:
    """Cross-validated mean label of each point's nearest labelled points."""
    spread = points.std(dim=0).clamp_min(1e-9)
    points = (points - points.mean(dim=0)) / spread
    order = torch.randperm(points.shape[0], generator=torch.Generator().manual_seed(seed))
    predicted = torch.zeros_like(values)
    for fold in range(folds):
        held = order[fold::folds]
        mask = torch.ones(points.shape[0], dtype=torch.bool)
        mask[held] = False
        train = mask.nonzero().squeeze(1)
        count = min(neighbours, int(train.shape[0]))
        for start in range(0, held.shape[0], 2048):
            rows = held[start : start + 2048]
            nearest = torch.cdist(points[rows], points[train]).topk(count, largest=False).indices
            predicted[rows] = values[train][nearest].mean(dim=1)
    return predicted


def knn_r2(
    points: Tensor, values: Tensor, *, neighbours: int = 30, folds: int = 5, seed: int = 0
) -> float:
    """How much of a continuous label the neighbourhood on the map explains.

    Each point's label is predicted by the mean label of its nearest points in
    the other folds; nothing is fitted to the labels.

    Args:
        points: ``(N, D)`` positions.
        values: ``(N,)`` labels.
        neighbours: Number of neighbours averaged.
        folds: Cross-validation folds.
        seed: Seed of the fold split.

    Returns:
        ``1 - SSE / SST`` of the prediction.
    """
    predicted = _neighbour_mean(points, values, neighbours, folds, seed)
    residual = float(((values - predicted) ** 2).sum())
    return 1.0 - residual / float(((values - values.mean()) ** 2).sum())


def knn_auc(
    points: Tensor, positive: Tensor, *, neighbours: int = 30, folds: int = 5, seed: int = 0
) -> float:
    """How well the neighbourhood on the map tells two labelled groups apart.

    Args:
        points: ``(N, D)`` positions of the labelled points.
        positive: ``(N,)`` boolean membership of the first group.
        neighbours: Number of neighbours averaged.
        folds: Cross-validation folds.
        seed: Seed of the fold split.

    Returns:
        Area under the ROC curve of the neighbours' share of the first group.

    Raises:
        ValueError: If one of the two groups is empty.
    """
    if not bool(positive.any()) or bool(positive.all()):
        raise ValueError("both groups need at least one point")
    score = _neighbour_mean(points, positive.to(points.dtype), neighbours, folds, seed)
    ranks = torch.zeros_like(score)
    order = torch.argsort(score + 1e-9 * torch.arange(score.shape[0], dtype=score.dtype))
    ranks[order] = torch.arange(1, score.shape[0] + 1, dtype=score.dtype)
    hits = float(positive.sum())
    misses = float(positive.shape[0]) - hits
    return (float(ranks[positive].sum()) - hits * (hits + 1) / 2) / (hits * misses)
