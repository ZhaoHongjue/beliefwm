"""Does a surge of one region of the map call that region's own people out?

Selection moves the crowd's mean: who speaks changes. The question here is
whether that is a property of camps (a camp surges and its members follow) or
of the whole crowd (everybody is more likely to speak on a busy day, whatever
their region). Every user seen in the last ``memory`` days is a candidate for
tomorrow; a logistic model gives their chance of being active from

* ``history``: their own activity (today, yesterday, a week ago, the last 7
  and ``memory`` days, days since last seen), tomorrow's weekday and their
  region;
* ``total surge``: plus how far today's log number of active users is above
  its mean of the previous ``memory`` days;
* ``region surge``: plus the same for the user's own region, relative to the
  total, alone and times "active today".

The model is fitted on the days before the cut and scored by log loss on the
days after. If ``region surge`` does not improve on ``total surge``,
mobilisation is common to all regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

VARIANTS: Final = ("history", "total surge", "region surge")
WEEK: Final = 7


@dataclass(frozen=True, slots=True)
class Candidates:
    """One row per (day, user seen in the last ``memory`` days).

    Attributes:
        day: Day of every row.
        history: (rows, 6) own-activity features.
        weekday: Weekday of the next day.
        region: Region of the user.
        total_surge: Today's total surge.
        region_surge: Today's surge of the user's region, relative to the total.
        active_next: Whether the user is active on the next day.
    """

    day: NDArray[np.int64]
    history: NDArray[np.float32]
    weekday: NDArray[np.int64]
    region: NDArray[np.int64]
    total_surge: NDArray[np.float32]
    region_surge: NDArray[np.float32]
    active_next: NDArray[np.bool_]


def regions(
    points: NDArray[np.float64], count: int, *, seed: int = 0, steps: int = 50
) -> NDArray[np.int64]:
    """Cut the map into ``count`` regions by k-means and return every point's region.

    Args:
        points: (users, dim) positions on the map.
        count: Number of regions.
        seed: Seed of the initial centres.
        steps: Number of Lloyd iterations.
    """
    rng = np.random.default_rng(seed)
    centres = points[rng.choice(points.shape[0], count, replace=False)].copy()
    label = np.zeros(points.shape[0], dtype=np.int64)
    for _ in range(steps):
        distance = ((points[:, None, :] - centres[None]) ** 2).sum(axis=2)
        label = distance.argmin(axis=1)
        for k in range(count):
            if (label == k).any():
                centres[k] = points[label == k].mean(axis=0)
    return label


def surge(counts: NDArray[np.float64], memory: int) -> NDArray[np.float64]:
    """Log count of each day minus the mean log count of the previous ``memory`` days.

    Args:
        counts: (days,) or (days, regions) counts.
        memory: Number of earlier days that define the usual level.
    """
    level = np.log1p(counts)
    above = np.zeros_like(level)
    for day in range(1, level.shape[0]):
        above[day] = level[day] - level[max(0, day - memory) : day].mean(axis=0)
    return above


def candidates(
    user: NDArray[np.int64],
    day: NDArray[np.int64],
    region: NDArray[np.int64],
    *,
    memory: int = 28,
) -> Candidates:
    """Build the candidate rows of every day but the last.

    Args:
        user: User of every event.
        day: Day (a non-negative integer) of every event.
        region: Region of every user (indexed by user id).
        memory: A user stays a candidate this many days after they were last active.
    """
    num_days, num_regions = int(day.max()) + 1, int(region.max()) + 1
    active = np.zeros((num_days, region.size), dtype=np.bool_)
    active[day, user] = True
    per_region = np.stack(
        [np.bincount(region[row], minlength=num_regions) for row in active]
    ).astype(np.float64)
    total = surge(per_region.sum(axis=1), memory)
    relative = surge(per_region, memory) - total[:, None]
    last = np.full(region.size, -memory, dtype=np.int64)
    parts: list[tuple[NDArray[np.int64], NDArray[np.float32]]] = []
    for today in range(num_days - 1):
        last[active[today]] = today
        who = np.flatnonzero(today - last < memory)
        window = active[max(0, today - memory + 1) : today + 1][::-1, who]
        back = [window[lag] if lag < window.shape[0] else np.zeros(who.size) for lag in (0, 1, 6)]
        columns = [
            *back,
            window[:WEEK].mean(axis=0),
            window.sum(axis=0) / memory,
            np.log1p(today - last[who]),
        ]
        parts.append((who, np.stack(columns, axis=1).astype(np.float32)))
    days = np.concatenate([np.full(who.size, d) for d, (who, _) in enumerate(parts)])
    users = np.concatenate([who for who, _ in parts])
    return Candidates(
        day=days,
        history=np.concatenate([history for _, history in parts]),
        weekday=(days + 1) % WEEK,
        region=region[users],
        total_surge=total[days].astype(np.float32),
        region_surge=relative[days, region[users]].astype(np.float32),
        active_next=active[days + 1, users],
    )


def features(rows: Candidates, variant: str, num_regions: int) -> torch.Tensor:
    """Design matrix of a variant (see the module docstring).

    Args:
        rows: Candidate rows.
        variant: One of ``VARIANTS``.
        num_regions: Number of regions.

    Raises:
        ValueError: If ``variant`` is unknown.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    blocks = [
        torch.from_numpy(rows.history),
        torch.nn.functional.one_hot(torch.from_numpy(rows.weekday), WEEK).float(),
        torch.nn.functional.one_hot(torch.from_numpy(rows.region), num_regions).float(),
    ]
    if variant != "history":
        blocks.append(torch.from_numpy(rows.total_surge)[:, None])
    if variant == "region surge":
        own = torch.from_numpy(rows.region_surge)[:, None]
        blocks += [own, own * torch.from_numpy(rows.history[:, :1])]
    return torch.cat(blocks, dim=1)


def fit_logistic(x: torch.Tensor, y: torch.Tensor, *, l2: float = 1e-4) -> torch.Tensor:
    """Weights (last one the intercept) of an L2-regularised logistic regression.

    Args:
        x: (rows, features) design matrix.
        y: (rows,) 0/1 targets.
        l2: Penalty on the squared weights.
    """
    design = torch.cat([x, torch.ones(x.shape[0], 1)], dim=1)
    weights = torch.zeros(design.shape[1], requires_grad=True)
    optimiser = torch.optim.LBFGS([weights], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(design @ weights, y)
        loss = loss + l2 * (weights[:-1] ** 2).sum()
        loss.backward()  # type: ignore[no-untyped-call]  # torch's backward is untyped
        return loss

    optimiser.step(closure)  # type: ignore[no-untyped-call]  # torch's step is untyped
    return weights.detach()


def activation_test(
    rows: Candidates, *, cut_day: int, num_regions: int, max_fit_rows: int = 2_000_000
) -> dict[str, float]:
    """Log loss of each variant on the candidate rows from ``cut_day`` on.

    Args:
        rows: Candidate rows of every day.
        cut_day: Rows of earlier days fit the model; the rest score it.
        num_regions: Number of regions.
        max_fit_rows: The fitting rows are subsampled to at most this many.
    """
    fit = np.flatnonzero(rows.day < cut_day)
    if fit.size > max_fit_rows:
        fit = np.random.default_rng(0).choice(fit, max_fit_rows, replace=False)
    test = np.flatnonzero(rows.day >= cut_day)
    target = torch.from_numpy(rows.active_next.astype(np.float32))
    losses: dict[str, float] = {}
    for variant in VARIANTS:
        x = features(rows, variant, num_regions)
        weights = fit_logistic(x[fit], target[fit])
        logits = x[test] @ weights[:-1] + weights[-1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target[test])
        losses[variant] = float(loss)
    return losses
