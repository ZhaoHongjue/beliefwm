"""The reversion base: compositions relax toward an attractor.

The world model's composition readout does not start from zero. It starts from
this base forecast and only corrects it, so the base is also scored on its own as
a control (:class:`ReversionBaseline`): whatever the world model adds must show up
as a gap above it.

The base is one mechanism estimated three ways, because no one estimator wins on
every corpus:

* ``alr`` -- one rate pulling the ALR coordinates toward their training mean;
* ``weighted`` -- ``(1 - r) s + r a`` in share space, rate and attractor fitted by
  least squares weighted by each target window's authors;
* ``field`` -- the same with the attractor moving linearly in the standardised
  log number of authors.

Forward chains inside the training steps choose the member; it is then refitted on
all of them. The control's histogram forecast is the observed histogram blended
toward the training histogram, the blend chosen on the same chains.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Final, Self

import numpy as np
from numpy.typing import NDArray

from beliefwm.baselines.base import Baseline
from beliefwm.baselines.likelihood import fit_concentration
from beliefwm.baselines.simplex import softmax
from beliefwm.evaluation.metrics import binned_w1
from beliefwm.evaluation.readout import alr, forward_chains
from beliefwm.population.series import PopulationSeries

# Rate grid of the share-space members.
BASE_RATES: Final = tuple(np.linspace(0.02, 0.7, 35).tolist())
# Per-window blend toward the training histogram, standing in for people leaving
# and arriving (newcomers look like the marginal, not like movers).
RENEWAL_RATES: Final = (0.0, 0.02, 0.05, 0.1, 0.2, 0.35)
_EPSILON: Final = 1e-6
_MEMBERS: Final = ("alr", "weighted", "field")


@dataclass(frozen=True, slots=True)
class ReversionBase:
    """One fitted member of the reversion family.

    Attributes:
        kind: ``"alr"``, ``"weighted"`` or ``"field"``.
        rate: Fraction of the gap to the attractor closed per window.
        anchor: ALR attractor (``alr`` only).
        attractor: Share-space attractor (``weighted`` and ``field``).
        loading: How the attractor moves per standard deviation of log authors (``field``).
        center: Mean training log authors.
        scale: Their standard deviation (1 when constant).
    """

    kind: str
    rate: float
    anchor: NDArray[np.float64] | None
    attractor: NDArray[np.float64] | None
    loading: NDArray[np.float64] | None
    center: float
    scale: float

    def forecast(
        self, shares: NDArray[np.float64], log_users: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """``(K, 3)`` next compositions from ``(K, 3)`` current ones and their log authors."""
        if self.anchor is not None:
            coordinates = alr(shares)
            return softmax(coordinates + self.rate * (self.anchor - coordinates))
        assert self.attractor is not None  # every share-space member has one
        attractor = self.attractor[None, :]
        if self.loading is not None:
            covariate = (log_users - self.center) / self.scale
            attractor = attractor + covariate[:, None] * self.loading[None, :]
        blended = np.clip((1.0 - self.rate) * shares + self.rate * attractor, _EPSILON, None)
        return np.asarray(blended / blended.sum(axis=1, keepdims=True), dtype=np.float64)


def _alr_member(
    shares: NDArray[np.float64], nexts: NDArray[np.float64], center: float, scale: float
) -> ReversionBase:
    """Least-squares scalar rate toward the mean ALR coordinates, clipped to ``[0, 1]``."""
    coordinates = alr(shares)
    anchor = coordinates.mean(axis=0)
    pull = anchor - coordinates
    denominator = float((pull**2).sum())
    deltas = alr(nexts) - coordinates
    rate = float((deltas * pull).sum() / denominator) if denominator > _EPSILON else 0.0
    return ReversionBase(
        kind="alr",
        rate=float(np.clip(rate, 0.0, 1.0)),
        anchor=anchor,
        attractor=None,
        loading=None,
        center=center,
        scale=scale,
    )


def _blend_member(
    shares: NDArray[np.float64],
    nexts: NDArray[np.float64],
    covariate: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    moving: bool,
) -> tuple[float, NDArray[np.float64]]:
    """Author-weighted least squares of the share-space blend, the rate profiled on a grid.

    Returns:
        The rate and the attractor coefficients (one row, or two when ``moving``).
    """
    design = (
        np.stack([np.ones(covariate.size), covariate], axis=1)
        if moving
        else np.ones((covariate.size, 1))
    )
    normalized = weights / max(float(weights.mean()), _EPSILON)
    best: tuple[float, float, NDArray[np.float64]] | None = None
    for rate in BASE_RATES:
        targets = (nexts - (1.0 - rate) * shares) / rate
        gram = (design.T * normalized) @ design + 1e-9 * np.eye(design.shape[1])
        beta = np.linalg.solve(gram, (design.T * normalized) @ targets)
        fitted = (1.0 - rate) * shares + rate * (design @ beta)
        error = float((normalized[:, None] * (nexts - fitted) ** 2).sum())
        if best is None or error < best[0]:
            best = (error, rate, beta)
    assert best is not None  # the rate grid is not empty
    return best[1], best[2]


def _family(
    shares: NDArray[np.float64],
    nexts: NDArray[np.float64],
    log_users: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> dict[str, ReversionBase]:
    """All three members fitted on the same transitions."""
    center = float(log_users.mean())
    scale = float(log_users.std()) or 1.0
    covariate = (log_users - center) / scale
    members = {"alr": _alr_member(shares, nexts, center, scale)}
    for kind, moving in (("weighted", False), ("field", True)):
        rate, beta = _blend_member(shares, nexts, covariate, weights, moving=moving)
        members[kind] = ReversionBase(
            kind=kind,
            rate=rate,
            anchor=None,
            attractor=np.asarray(beta[0], dtype=np.float64),
            loading=np.asarray(beta[1], dtype=np.float64) if moving else None,
            center=center,
            scale=scale,
        )
    return members


def fit_reversion_base(series: PopulationSeries, steps: NDArray[np.int64]) -> ReversionBase:
    """Choose a member on forward chains over ``steps``, then refit it on all of them.

    The member with the lowest summed squared share error over the chains wins;
    ``alr`` when no chain is long enough.
    """
    log_users = np.log(series.users.astype(np.float64))
    weights = series.counts.sum(axis=1).astype(np.float64)
    errors = dict.fromkeys(_MEMBERS, 0.0)
    chains = forward_chains(steps.size)
    for cut, stop in chains:
        prefix, validation = steps[:cut], steps[cut:stop]
        family = _family(
            series.shares[prefix],
            series.shares[prefix + 1],
            log_users[prefix],
            weights[prefix + 1],
        )
        for name, member in family.items():
            predicted = member.forecast(series.shares[validation], log_users[validation])
            errors[name] += float(((predicted - series.shares[validation + 1]) ** 2).sum())
    choice = min(errors, key=lambda name: errors[name]) if chains else "alr"
    family = _family(
        series.shares[steps], series.shares[steps + 1], log_users[steps], weights[steps + 1]
    )
    return family[choice]


def target_marginal(series: PopulationSeries, steps: NDArray[np.int64]) -> NDArray[np.float64]:
    """The pooled histogram of the target windows ``steps + 1``."""
    pooled = series.bin_counts[steps + 1].astype(np.float64).sum(axis=0)
    return np.asarray(pooled / pooled.sum(), dtype=np.float64)


def renew(
    histogram: NDArray[np.float64], marginal: NDArray[np.float64], rate: float
) -> NDArray[np.float64]:
    """Blend histograms a fraction ``rate`` of the way to ``marginal``."""
    return np.asarray((1.0 - rate) * histogram + rate * marginal, dtype=np.float64)


def compounded(rate: float, lead: int) -> float:
    """The blend after ``lead`` windows of per-window renewal ``rate``."""
    return 1.0 - (1.0 - rate) ** lead


def fit_renewal(series: PopulationSeries, steps: NDArray[np.int64]) -> float:
    """The renewal rate with the lowest histogram W1 on forward chains (smallest on ties)."""
    errors = dict.fromkeys(RENEWAL_RATES, 0.0)
    chains = forward_chains(steps.size)
    for cut, stop in chains:
        marginal = target_marginal(series, steps[:cut])
        validation = steps[cut:stop]
        targets = series.density[validation + 1]
        for rate in RENEWAL_RATES:
            predicted = np.stack(
                [renew(series.density[step], marginal, rate) for step in validation]
            )
            errors[rate] += float(binned_w1(predicted, targets, series.edges).sum())
    if not chains:
        return 0.0
    return min(errors, key=lambda rate: (errors[rate], rate))


@dataclass(frozen=True, slots=True)
class ReversionBaseline(Baseline):
    """The reversion base on its own: the world model's readout without the world model.

    Attributes:
        base: The fitted base; ``None`` until fitted.
        renewal: Per-window blend of the histogram toward the training histogram.
        marginal: The training histogram.
        dispersion: The fitted concentration.
    """

    base: ReversionBase | None = None
    renewal: float = 0.0
    marginal: NDArray[np.float64] | None = field(default=None, repr=False)
    dispersion: float = float("inf")

    @property
    def name(self) -> str:
        return "reversion-base"

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> Self:
        fitted = replace(
            self,
            base=fit_reversion_base(series, steps),
            renewal=fit_renewal(series, steps),
            marginal=target_marginal(series, steps),
        )
        shares = fitted.predicted_shares(series, steps)
        return replace(fitted, dispersion=fit_concentration(series.counts[steps + 1], shares))

    def _fitted(self) -> tuple[ReversionBase, NDArray[np.float64]]:
        if self.base is None or self.marginal is None:
            raise RuntimeError("reversion-base must be fitted before use")
        return self.base, self.marginal

    def advance(
        self, state: NDArray[np.float64], series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        base, _ = self._fitted()
        return base.forecast(state, np.log(series.users[steps].astype(np.float64)))

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        _, marginal = self._fitted()
        return np.stack([renew(series.density[step], marginal, self.renewal) for step in steps])

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        _, marginal = self._fitted()
        return np.stack(
            [
                renew(series.density[start], marginal, compounded(self.renewal, lead + 1))
                for lead in range(horizon)
            ]
        )

    @property
    def concentration(self) -> float:
        return self.dispersion

    @property
    def num_params(self) -> int:
        """Rate and attractor (counted as four, as before), plus the concentration."""
        return 5

    def parameters(self) -> dict[str, Any]:
        base, _ = self._fitted()
        return {
            "member": base.kind,
            "rate": round(base.rate, 4),
            "renewal": self.renewal,
            "concentration": round(self.dispersion, 2),
        }
