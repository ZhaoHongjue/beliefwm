"""Scores as JSON and as a plain-text table."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from beliefwm.evaluation.harness import FoldScore, ModelScore, OneStepScore, RolloutScore
from beliefwm.evaluation.metrics import METRICS


def round_significant(value: float, digits: int = 4) -> float | None:
    """Round to ``digits`` significant digits, so small errors stay readable; NaN is ``None``."""
    if np.isnan(value):
        return None
    if not np.isfinite(value) or value == 0.0:
        return float(value)
    magnitude = int(np.floor(np.log10(abs(value))))
    return float(round(value, digits - 1 - magnitude))


def _curve(values: NDArray[np.float64]) -> list[float | None]:
    return [round_significant(float(value)) for value in values]


def one_step_dict(score: OneStepScore) -> dict[str, Any]:
    """A one-step score as JSON."""
    payload: dict[str, Any] = {
        "windows": score.windows,
        "log_likelihood": round_significant(score.log_likelihood, 6),
    }
    payload.update({name: round_significant(getattr(score, name)) for name in METRICS})
    return payload


def rollout_dict(score: RolloutScore) -> dict[str, Any]:
    """A free-run score as JSON: means over leads, then the curves by lead."""
    payload: dict[str, Any] = {"origins": score.origins}
    payload.update({f"mean_{name}": round_significant(score.mean(name)) for name in METRICS})
    payload["samples_by_lead"] = score.samples.tolist()
    payload.update({f"{name}_by_lead": _curve(getattr(score, name)) for name in METRICS})
    return payload


def fold_dict(score: FoldScore) -> dict[str, Any]:
    """One fold as JSON."""
    return {
        "fold": score.fold,
        "train_steps": score.train_steps,
        "one_step": one_step_dict(score.one_step),
        "rollout": rollout_dict(score.rollout),
    }


def model_dict(score: ModelScore) -> dict[str, Any]:
    """Everything about one forecaster as JSON."""
    return {
        "model": score.name,
        "num_params": score.num_params,
        "in_sample_log_likelihood": round(score.in_sample, 2),
        "aic": round(score.aic, 2),
        "bic": round(score.bic, 2),
        "parameters": score.parameters,
        "one_step": one_step_dict(score.one_step),
        "rollout": rollout_dict(score.rollout),
        "folds": [fold_dict(fold) for fold in score.folds],
    }


def score_table(scores: Sequence[ModelScore]) -> str:
    """The headline numbers of several forecasters, one row each."""
    header = (
        f"{'model':<18}{'class W1':>10}{'dens W1':>10}{'dens MMD':>10}{'LL/window':>11}"
        f"{'run cW1':>10}{'run dW1':>10}{'run MMD':>10}"
    )
    rows = [header]
    for score in scores:
        step, run = score.one_step, score.rollout
        rows.append(
            f"{score.name:<18}{step.class_w1:>10.4f}{step.density_w1:>10.4f}"
            f"{step.density_mmd:>10.4f}{step.log_likelihood:>11.3f}"
            f"{run.mean('class_w1'):>10.4f}{run.mean('density_w1'):>10.4f}"
            f"{run.mean('density_mmd'):>10.4f}"
        )
    return "\n".join(rows)
