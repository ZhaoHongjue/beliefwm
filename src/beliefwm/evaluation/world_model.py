"""BeliefWMv1 as a forecaster of the population series, and its control.

Fairness rules:

* every fold **trains a new model from scratch on its training steps** -- a belief
  space that had seen its test windows would win by leakage alone. Trained models
  are cached on disk by configuration, training steps and data, so re-scoring
  never retrains;
* stance scores never reach the encoder or the predictor; they calibrate only the
  readouts on top, which are refitted per fold on training windows;
* every choice a readout makes (ridge strength, reversion member, transport knobs)
  is made on forward chains inside the training steps.

The **composition** forecast is the reversion base (:mod:`.reversion`) plus a ridge
correction read off the pushed crowd's mean and variance; the correction may be
zero when the chains say it does not help. The **histogram** forecast moves each
observed user by the drift (:mod:`.transport`). A free run pushes the crowd again
and again and chains the base on its own forecasts.

``readout-current`` is the control: the same readout on the crowd *before* the
push, frozen during a free run, and the observed histogram renewed. Its gap to the
world model is what pushing contributes; its gap to ``reversion-base`` is what the
belief space contributes.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import NDArray

from beliefwm.baselines.likelihood import dirichlet_multinomial_logpmf, fit_concentration
from beliefwm.baselines.simplex import softmax
from beliefwm.evaluation.crowds import EncodedWindows, check_alignment, window_stances
from beliefwm.evaluation.readout import RidgeReadout, alr, fit_chained_ridge
from beliefwm.evaluation.reversion import (
    ReversionBase,
    compounded,
    fit_renewal,
    fit_reversion_base,
    renew,
    target_marginal,
)
from beliefwm.evaluation.transport import (
    StanceMap,
    TransportDensity,
    UserShift,
    fit_stance_map,
    select_transport,
    user_shift,
)
from beliefwm.model.belief_wm_v1 import BeliefWMv1
from beliefwm.population.series import PopulationSeries
from beliefwm.train.config import TrainConfig
from beliefwm.train.saving import load_model, save_model
from beliefwm.train.trainer import ModelConfig, WorldModel, train
from beliefwm.train.windows import WindowIndex

logger = logging.getLogger(__name__)


class ModelSource(Protocol):
    """Gives the model trained on a set of steps."""

    def model_for(self, steps: NDArray[np.int64]) -> WorldModel:
        """The model trained from scratch on transitions out of ``steps``."""
        ...


def data_fingerprint(index: WindowIndex) -> str:
    """Digest of the windows and the embedding store, without hashing gigabytes."""
    digest = hashlib.sha256()
    digest.update(index.starts.tobytes())
    digest.update(index.users_per_window.tobytes())
    digest.update(repr(tuple(index.embeddings.shape)).encode())
    digest.update(np.ascontiguousarray(index.embeddings[0]).tobytes())
    digest.update(np.ascontiguousarray(index.embeddings[-1]).tobytes())
    return digest.hexdigest()


class ActionSchedule(Protocol):
    """Gives the news actions a model trained on a set of steps sees."""

    def __call__(self, steps: NDArray[np.int64]) -> NDArray[np.float32] | None:
        """``(K, A)`` actions of every transition, or ``None`` for no news."""
        ...


class TrainedModels:
    """Trains one model per set of training steps, caching it in memory and on disk.

    Args:
        index: The dataset's windows.
        model_config: The model to train.
        train_config: How to train it (the device is not part of the cache key).
        cache_dir: Where trained models are kept; ``None`` keeps them in memory only.
        actions: The news actions of a model trained on given steps (they
            may depend on the steps through the news gate); ``None`` for none.
    """

    def __init__(
        self,
        index: WindowIndex,
        model_config: ModelConfig,
        train_config: TrainConfig,
        cache_dir: Path | None = None,
        actions: ActionSchedule | None = None,
    ) -> None:
        self.index = index
        self.model_config = model_config
        self.train_config = train_config
        self.cache_dir = cache_dir
        self.actions = actions
        self._fingerprint = data_fingerprint(index)
        self._memory: dict[bytes, WorldModel] = {}

    def actions_for(self, steps: NDArray[np.int64]) -> NDArray[np.float32] | None:
        """The actions a model trained on ``steps`` sees."""
        return None if self.actions is None else self.actions(steps)

    def key(self, steps: NDArray[np.int64]) -> str:
        """The cache key of a training run on ``steps``."""
        settings = asdict(self.train_config)
        settings.pop("device")
        recipe = {"model": asdict(self.model_config), "train": settings}
        digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode())
        digest.update(np.ascontiguousarray(steps, dtype=np.int64).tobytes())
        digest.update(self._fingerprint.encode())
        actions = self.actions_for(steps)
        if actions is not None:
            digest.update(np.ascontiguousarray(actions, dtype=np.float32).tobytes())
        return digest.hexdigest()[:32]

    def model_for(self, steps: NDArray[np.int64]) -> WorldModel:
        """The model trained from scratch on transitions out of ``steps``."""
        memory_key = np.ascontiguousarray(steps, dtype=np.int64).tobytes()
        model = self._memory.get(memory_key)
        if model is not None:
            return model
        path = None if self.cache_dir is None else self.cache_dir / f"{self.key(steps)}.pt"
        if path is not None and path.is_file():
            logger.info("Loading the model for %d steps from %s", steps.size, path)
            model = load_model(path, self.train_config.device)
        else:
            logger.info("Training a model on %d steps", steps.size)
            model = train(
                self.model_config,
                self.index,
                steps,
                self.train_config,
                actions=self.actions_for(steps),
            ).model
            if path is not None:
                save_model(model, path)
        self._memory[memory_key] = model
        return model


class WorldModelRuns:
    """The trained and encoded model of each fold, shared by the forecasters.

    Args:
        source: Where trained models come from.
        index: The dataset's windows; must cut the same windows as ``series``.
        series: The population series.
        post_stances: Every store row's pooled stance (NaN for dropped posts).

    Raises:
        ValueError: If ``index`` and ``series`` cut different windows.
    """

    def __init__(
        self,
        source: ModelSource,
        index: WindowIndex,
        series: PopulationSeries,
        post_stances: NDArray[np.float64],
    ) -> None:
        check_alignment(index, series)
        self.source = source
        self.index = index
        self.series = series
        self.stances = [window_stances(index, post_stances, k) for k in range(index.num_windows)]
        self._encoded: dict[bytes, EncodedWindows] = {}

    def encoded(self, steps: NDArray[np.int64]) -> EncodedWindows:
        """The model trained on ``steps``, applied to every window.

        Raises:
            TypeError: If the source trains a model without BeliefWMv1's push.
        """
        key = np.ascontiguousarray(steps, dtype=np.int64).tobytes()
        if key not in self._encoded:
            model = self.source.model_for(steps)
            if not isinstance(model, BeliefWMv1):
                raise TypeError("the BeliefWMv1 readouts need a BeliefWMv1 or BeliefWMv2")
            self._encoded[key] = EncodedWindows.encode(model, self.index)
        return self._encoded[key]

    def check(self, series: PopulationSeries) -> None:
        """Raise ``ValueError`` unless ``series`` is the series these runs were built for."""
        if series is not self.series and not np.array_equal(series.starts, self.series.starts):
            raise ValueError("these runs were built for a different population series")


def _log_users(series: PopulationSeries, steps: NDArray[np.int64]) -> NDArray[np.float64]:
    return np.log(series.users[steps].astype(np.float64))


@dataclass(frozen=True, slots=True)
class CompositionReadout:
    """Reversion base plus a ridge correction of its ALR coordinates.

    Attributes:
        base: The reversion base.
        ridge: The correction, read off crowd states (zero when it did not validate).
    """

    base: ReversionBase
    ridge: RidgeReadout

    @classmethod
    def fit(
        cls, series: PopulationSeries, steps: NDArray[np.int64], features: NDArray[np.float64]
    ) -> CompositionReadout:
        """Fit the base, then the correction on what it leaves unexplained."""
        base = fit_reversion_base(series, steps)
        center = alr(base.forecast(series.shares[steps], _log_users(series, steps)))
        ridge = fit_chained_ridge(features, alr(series.shares[steps + 1]) - center)
        return cls(base, ridge)

    def forecast(
        self,
        shares: NDArray[np.float64],
        log_users: NDArray[np.float64],
        features: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """``(K, 3)`` next compositions."""
        center = alr(self.base.forecast(shares, log_users))
        return softmax(center + self.ridge.coordinates(features))

    def chain(
        self, series: PopulationSeries, start: int, features: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """A free run from window ``start``; ``features[h]`` backs lead ``h + 1``."""
        current = series.shares[start : start + 1]
        run = np.empty((features.shape[0], 3), dtype=np.float64)
        for offset in range(features.shape[0]):
            step = np.asarray([start + offset], dtype=np.int64)
            current = self.forecast(
                current, _log_users(series, step), features[offset : offset + 1]
            )
            run[offset] = current[0]
        return run

    def summary(self) -> dict[str, Any]:
        """The readout's choices."""
        alpha = self.ridge.alpha
        return {
            "reversion_member": self.base.kind,
            "reversion_rate": round(self.base.rate, 4),
            # None is the no-correction choice; an infinite float is not valid JSON.
            "correction_alpha": alpha if np.isfinite(alpha) else None,
        }


@dataclass(frozen=True, slots=True)
class _Fitted:
    """What one fold's fit produced."""

    windows: EncodedWindows
    readout: CompositionReadout
    dispersion: float


@dataclass(frozen=True, slots=True)
class WorldModelForecaster:
    """BeliefWMv1 as a forecaster.

    Attributes:
        runs: The fold models, shared with the control.
        seed: Seed of the predictor's noise during forecasting.
    """

    runs: WorldModelRuns = field(repr=False)
    seed: int = 0
    fitted: _Fitted | None = field(default=None, repr=False)
    transport: TransportDensity | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return "belief-wm-v1"

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> Self:
        self.runs.check(series)
        windows = self.runs.encoded(steps)
        pushed = windows.pushed_states(steps, self.seed)
        readout = CompositionReadout.fit(series, steps, pushed)
        predicted = readout.forecast(series.shares[steps], _log_users(series, steps), pushed)
        fitted = _Fitted(windows, readout, fit_concentration(series.counts[steps + 1], predicted))
        return replace(self, fitted=fitted, transport=self._fit_transport(windows, series, steps))

    def _fit_transport(
        self, windows: EncodedWindows, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> TransportDensity:
        seen = np.unique(np.concatenate([steps, steps + 1]))
        stance_map = fit_stance_map(
            [windows.beliefs(int(k)) for k in seen], [self.runs.stances[int(k)] for k in seen]
        )
        if stance_map is None:
            raise ValueError("too few scored users to map beliefs to stances")
        users = [self._users(windows, stance_map, int(t)) for t in steps]
        return select_transport(
            stance_map, users, series.density[steps + 1], series.bin_counts[steps + 1], series.edges
        )

    def _users(self, windows: EncodedWindows, stance_map: StanceMap, window: int) -> UserShift:
        moved = windows.drifted(windows.clouds[window]).cpu().numpy().astype(np.float64)
        return user_shift(stance_map, windows.beliefs(window), moved, self.runs.stances[window])

    def _require(self) -> tuple[_Fitted, TransportDensity]:
        if self.fitted is None or self.transport is None:
            raise RuntimeError(f"{self.name} must be fitted before use")
        return self.fitted, self.transport

    def predicted_shares(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        fitted, _ = self._require()
        pushed = fitted.windows.pushed_states(steps, self.seed)
        return fitted.readout.forecast(series.shares[steps], _log_users(series, steps), pushed)

    def rollout(self, series: PopulationSeries, start: int, horizon: int) -> NDArray[np.float64]:
        fitted, _ = self._require()
        states = fitted.windows.free_run_states(start, horizon, self.seed)
        return fitted.readout.chain(series, start, states)

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        fitted, transport = self._require()
        return np.stack(
            [
                transport.forecast(
                    self._users(fitted.windows, transport.stance_map, int(t)), series.edges
                )
                for t in steps
            ]
        )

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        fitted, transport = self._require()
        windows, stance_map = fitted.windows, transport.stance_map
        origin = stance_map(windows.beliefs(start))
        observed = self.runs.stances[start]
        anchored = np.where(np.isfinite(observed), observed, origin)
        return np.stack(
            [
                transport.forecast(
                    UserShift(anchored, stance_map(moved) - origin),
                    series.edges,
                    blend=compounded(transport.renewal, lead + 1),
                )
                for lead, moved in enumerate(windows.drift_path(start, horizon))
            ]
        )

    def log_likelihoods(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        fitted, _ = self._require()
        shares = self.predicted_shares(series, steps)
        return dirichlet_multinomial_logpmf(series.counts[steps + 1], shares, fitted.dispersion)

    @property
    def num_params(self) -> int:
        """Model, correction, base (four), stance map and concentration."""
        fitted, transport = self._require()
        model = sum(parameter.numel() for parameter in fitted.windows.model.parameters())
        stance = transport.stance_map.readout.num_params
        return int(model + fitted.readout.ridge.num_params + 4 + stance + 1)

    def parameters(self) -> dict[str, Any]:
        fitted, transport = self._require()
        return {
            "concentration": round(fitted.dispersion, 2),
            **fitted.readout.summary(),
            "stance_alpha": transport.stance_map.readout.alpha,
            "transport_scale": transport.scale,
            "transport_renewal": transport.renewal,
            "predictor": asdict(fitted.windows.model.predictor.summary()),
        }


@dataclass(frozen=True, slots=True)
class CurrentStateForecaster:
    """The control: the world model's readout on the crowd before the push.

    Attributes:
        runs: The fold models, shared with the world model.
    """

    runs: WorldModelRuns = field(repr=False)
    fitted: _Fitted | None = field(default=None, repr=False)
    renewal: float = 0.0
    marginal: NDArray[np.float64] | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        return "readout-current"

    def fit(self, series: PopulationSeries, steps: NDArray[np.int64]) -> Self:
        self.runs.check(series)
        windows = self.runs.encoded(steps)
        states = windows.states[steps]
        readout = CompositionReadout.fit(series, steps, states)
        predicted = readout.forecast(series.shares[steps], _log_users(series, steps), states)
        fitted = _Fitted(windows, readout, fit_concentration(series.counts[steps + 1], predicted))
        return replace(
            self,
            fitted=fitted,
            renewal=fit_renewal(series, steps),
            marginal=target_marginal(series, steps),
        )

    def _require(self) -> tuple[_Fitted, NDArray[np.float64]]:
        if self.fitted is None or self.marginal is None:
            raise RuntimeError(f"{self.name} must be fitted before use")
        return self.fitted, self.marginal

    def predicted_shares(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        fitted, _ = self._require()
        states = fitted.windows.states[steps]
        return fitted.readout.forecast(series.shares[steps], _log_users(series, steps), states)

    def rollout(self, series: PopulationSeries, start: int, horizon: int) -> NDArray[np.float64]:
        fitted, _ = self._require()
        frozen = np.repeat(fitted.windows.states[start : start + 1], horizon, axis=0)
        return fitted.readout.chain(series, start, frozen)

    def predicted_density(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        _, marginal = self._require()
        return np.stack([renew(series.density[t], marginal, self.renewal) for t in steps])

    def rollout_density(
        self, series: PopulationSeries, start: int, horizon: int
    ) -> NDArray[np.float64]:
        _, marginal = self._require()
        return np.stack(
            [
                renew(series.density[start], marginal, compounded(self.renewal, lead + 1))
                for lead in range(horizon)
            ]
        )

    def log_likelihoods(
        self, series: PopulationSeries, steps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        fitted, _ = self._require()
        shares = self.predicted_shares(series, steps)
        return dirichlet_multinomial_logpmf(series.counts[steps + 1], shares, fitted.dispersion)

    @property
    def num_params(self) -> int:
        """Encoder, correction and concentration."""
        fitted, _ = self._require()
        model = sum(parameter.numel() for parameter in fitted.windows.model.parameters())
        return int(model + fitted.readout.ridge.num_params + 1)

    def parameters(self) -> dict[str, Any]:
        fitted, _ = self._require()
        return {
            "concentration": round(fitted.dispersion, 2),
            **fitted.readout.summary(),
            "renewal": self.renewal,
        }
