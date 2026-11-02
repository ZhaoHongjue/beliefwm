"""A trained world model applied to every window: crowds, their statistics, their pushes.

Everything here runs without gradients. A crowd's *state* is its per-dimension
mean and variance (weighted for a pushed crowd, whose turnover mixes in reservoir
points); the readouts are fitted on states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from beliefwm.model.belief_wm_v1 import BeliefWMv1
from beliefwm.module.measure import Measure
from beliefwm.population.series import PopulationSeries
from beliefwm.train.windows import WindowIndex

# Points a free-running crowd may hold before it is resampled.
ROLLOUT_CAP = 4096


def _numpy(tensor: Tensor) -> NDArray[np.float64]:
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)


def crowd_state(points: Tensor) -> NDArray[np.float64]:
    """``(2d,)`` per-dimension mean and variance of an observed crowd."""
    count = float(points.shape[0])
    means = points.sum(dim=0) / count
    variances = ((points**2).sum(dim=0) / count - means**2).clamp(min=0.0)
    return _numpy(torch.cat([means, variances]))


def measure_state(crowd: Measure) -> NDArray[np.float64]:
    """``(2d,)`` weighted per-dimension mean and variance of a (pushed) crowd."""
    weights = (crowd.weights / crowd.weights.sum()).unsqueeze(1)
    means = (weights * crowd.points).sum(dim=0)
    variances = ((weights * crowd.points**2).sum(dim=0) - means**2).clamp(min=0.0)
    return _numpy(torch.cat([means, variances]))


def window_stances(
    index: WindowIndex, post_stances: NDArray[np.float64], window: int
) -> NDArray[np.float64]:
    """``(U,)`` each author's mean post stance in one window, in crowd order (NaN if unscored)."""
    posts = index.window(window)
    sums = np.zeros(posts.num_users, dtype=np.float64)
    counts = np.zeros(posts.num_users, dtype=np.float64)
    np.add.at(sums, posts.post_user, post_stances[posts.rows])
    np.add.at(counts, posts.post_user, 1.0)
    return np.where(counts > 0, sums / np.where(counts > 0, counts, 1.0), np.nan)


def check_alignment(index: WindowIndex, series: PopulationSeries) -> None:
    """Raise ``ValueError`` unless the index's windows are the series' windows."""
    if not (
        np.array_equal(index.starts, series.starts)
        and np.array_equal(index.users_per_window, series.users)
    ):
        raise ValueError("the window index and the population series cut different windows")


@dataclass(frozen=True, slots=True)
class EncodedWindows:
    """One trained model's view of every window.

    Attributes:
        model: The trained model, in eval mode.
        clouds: Per window, the ``(U, d)`` crowd on the model's device.
        states: ``(K, 2d)`` each crowd's mean and variance.
    """

    model: BeliefWMv1
    clouds: list[Tensor]
    states: NDArray[np.float64]

    @classmethod
    def encode(cls, model: BeliefWMv1, index: WindowIndex) -> EncodedWindows:
        """Encode every window of ``index`` with ``model``."""
        device = next(model.parameters()).device
        clouds = []
        with torch.no_grad():
            for window in range(index.num_windows):
                posts = index.window(window)
                embeddings = np.asarray(index.embeddings[posts.rows], dtype=np.float32)
                crowd = model.crowd(
                    torch.from_numpy(embeddings).to(device),
                    torch.from_numpy(posts.post_user).to(device),
                    posts.num_users,
                )
                clouds.append(crowd.points)
        return cls(model, clouds, np.stack([crowd_state(cloud) for cloud in clouds]))

    def beliefs(self, window: int) -> NDArray[np.float64]:
        """``(U, d)`` one window's crowd as float64."""
        return _numpy(self.clouds[window])

    def pushed_states(self, steps: NDArray[np.int64], seed: int) -> NDArray[np.float64]:
        """``(K, 2d)`` the state of each listed crowd after one push, noise from ``seed``.

        One generator serves the windows in the order given, so a set of steps
        always gets the same noise.
        """
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            return np.stack(
                [
                    measure_state(self.model.step(Measure.uniform(self.clouds[int(t)]), generator))
                    for t in steps
                ]
            )

    def drifted(self, points: Tensor) -> Tensor:
        """Each point moved by the drift alone: no noise, no turnover, row order kept."""
        with torch.no_grad():
            moved = points + self.model.predictor.field(Measure.uniform(points))
            return torch.relu(moved)

    def free_run_states(self, start: int, horizon: int, seed: int) -> NDArray[np.float64]:
        """``(horizon, 2d)`` states of a free run of the crowd of window ``start``."""
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            crowds = self.model.rollout(
                Measure.uniform(self.clouds[start]), horizon, generator, cap=ROLLOUT_CAP
            )
        return np.stack([measure_state(crowd) for crowd in crowds])

    def drift_path(self, start: int, horizon: int) -> list[NDArray[np.float64]]:
        """Window ``start``'s users drifted again and again: row ``u`` stays user ``u``."""
        current = self.clouds[start]
        path = []
        for _ in range(horizon):
            current = self.drifted(current)
            path.append(_numpy(current))
        return path
