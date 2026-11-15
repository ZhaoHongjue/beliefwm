"""Forecast the crowd's LLM stance histogram from the daily series of BeliefWMv6 runs.

Reads the files written by ``scripts/run_belief_wm_v6.py --dump`` (one per fold
and seed) and scores, for the next window and for the whole next day:

* ``persistence``: the histogram of the window (day) before;
* ``constant``: the training histogram;
* ``renewed``: the one before, blended toward the training histogram;
* ``population filter``: one filtered stance state for the whole crowd;
* ``prototype filter``: a filtered stance state per prototype, mixed by the
  composition the model forecasts (``x model``), by the composition of the
  window before (``x today``) or by the one that came (``x oracle``, a bound).

Every choice (the blend, the filters' decay and pseudo-count) is made on the
training rows of the fold. Scores are pooled over the test rows of all runs.

    scripts/run_belief_wm_v6_folds.sh s_main "0 1 2" --dump outputs/v6/days
    uv run python scripts/stance_belief_wm_v6.py outputs/v6/days/s_main
"""

from __future__ import annotations

import argparse
import glob
from multiprocessing import Pool

import numpy as np
from numpy.typing import NDArray

from beliefwm.v6.stance import (
    DECAYS,
    METRICS,
    PSEUDO_COUNTS,
    filtered,
    histograms,
    mixture,
    renewed,
    wasserstein,
)

Array = NDArray[np.float64]
Rows = NDArray[np.int64]
MIN_SCORED = 30.0


def level(
    counts: Array,
    shares: dict[str, Array],
    state_rows: Rows,
    kept: dict[float, float],
    train: Rows,
    test: Rows,
    weight: Array,
    usual: Array,
    everyone: Array,
    states: dict[tuple[float, float], Array],
    crowd: dict[tuple[float, float], Array],
) -> dict[str, float]:
    """Scores of every forecast of one level (windows or days).

    Args:
        counts: ``(R + 1, B, K)`` speakers of every period by stance bin and prototype.
        shares: Forecast shares of the scored speakers at every target, ``(R, K)`` each.
        state_rows: ``(R,)`` the window whose filter state each forecast starts from.
        kept: For every decay, the share of a state's deviation left at the target.
        train: Training rows (row ``r`` forecasts period ``r + 1``).
        test: Test rows.
        weight: ``(R,)`` weight of every row.
        usual: ``(B, K)`` usual histogram of every prototype.
        everyone: ``(B, 1)`` usual histogram of the whole crowd.
        states: Prototype states of every window, by ``(decay, pseudo)``.
        crowd: The same for the whole crowd as one group.
    """
    seen = histograms(counts)
    goal = seen[1:]

    def error(forecast: Array, rows: Rows) -> float:
        return float(np.average(wasserstein(goal[rows], forecast[rows]), weights=weight[rows]))

    forecasts = {
        "persistence": seen[:-1],
        "constant": np.repeat(everyone.T, goal.shape[0], axis=0),
        "renewed": renewed(seen[:-1], everyone[:, 0], goal, train, weight),
    }
    one = np.ones((goal.shape[0], 1))
    grid = {
        key: mixture(state[state_rows], everyone, one, kept[key[0]]) for key, state in crowd.items()
    }
    forecasts["population filter"] = grid[min(grid, key=lambda key: error(grid[key], train))]
    for name, share in shares.items():
        grid = {
            key: mixture(state[state_rows], usual, share, kept[key[0]])
            for key, state in states.items()
        }
        forecasts[f"prototype filter x {name}"] = grid[
            min(grid, key=lambda key: error(grid[key], train))
        ]
    return {
        f"{metric}:{name}": float(
            np.average(score(goal[test], forecast[test]), weights=weight[test])
        )
        for name, forecast in forecasts.items()
        for metric, score in METRICS.items()
    }


def run(path: str) -> dict[str, float]:
    """Scores of one fold of one seed, for the next window and the next day."""
    saved = np.load(path)
    counts = saved["window_classes"].astype(np.float64)
    composition = saved["window_composition"]
    train, test = saved["window_train"], saved["window_test"]
    cut = int(train.max()) + 2
    scored = counts.sum(axis=(1, 2))
    enough = scored >= MIN_SCORED
    train = train[enough[train] & enough[train + 1]]
    test = test[enough[test] & enough[test + 1]]
    usual = counts[:cut].sum(axis=0) / counts[:cut].sum(axis=(0, 1))
    everyone = counts[:cut].sum(axis=(0, 2))[:, None] / counts[:cut].sum()
    share = counts.sum(axis=1) / np.maximum(scored, 1e-9)[:, None]
    # scored speakers per speaker, by prototype
    ratio = share[:cut][enough[:cut]].mean(axis=0) / composition[:cut][enough[:cut]].mean(axis=0)

    def among_scored(target: Array) -> Array:
        raw = np.clip(target, 1e-9, None) * ratio
        out: Array = raw / raw.sum(axis=-1, keepdims=True)
        return out

    keys = [(decay, pseudo) for decay in DECAYS for pseudo in PSEUDO_COUNTS]
    states = {key: filtered(counts, usual, *key) for key in keys}
    crowd = {key: filtered(counts.sum(axis=2, keepdims=True), everyone, *key) for key in keys}
    windows = counts.shape[0]
    out = {
        f"window_{name}": value
        for name, value in level(
            counts,
            {
                "model": among_scored(saved["window_forecast"]),
                "today": among_scored(composition[:-1]),
                "oracle": among_scored(composition[1:]),
            },
            np.arange(windows - 1),
            {decay: decay for decay in DECAYS},
            train,
            test,
            saved["window_weight"],
            usual,
            everyone,
            states,
            crowd,
        ).items()
    }
    out["window_rows"] = float(test.size)
    # the whole next day, from the state at the end of the day before
    profile = saved["volume_profile"]
    per_day = profile.shape[0]
    days = windows // per_day
    day_counts = counts[: days * per_day].reshape(days, per_day, *counts.shape[1:]).sum(axis=1)
    day_composition = saved["composition"]
    hours = np.arange(1, per_day + 1)
    out |= {
        f"day_{name}": value
        for name, value in level(
            day_counts,
            {
                "model": among_scored(saved["forecast_model"]),
                "today": among_scored(day_composition[:-1]),
                "oracle": among_scored(day_composition[1:]),
            },
            np.arange(per_day - 1, (days - 1) * per_day, per_day),
            {decay: float((profile * decay**hours).sum()) for decay in DECAYS},
            saved["train"],
            saved["test"],
            saved["weight"],
            usual,
            everyone,
            states,
            crowd,
        ).items()
    }
    out["day_rows"] = float(saved["test"].size)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="path prefix of the dumped runs, before _f<fold>")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    for prefix in args.runs:
        paths = sorted(glob.glob(f"{prefix}_f*_s*.npz"))
        with Pool(min(args.workers, len(paths))) as pool:
            rows = pool.map(run, paths)
        print(f"\n{prefix}: {len(rows)} runs\n")
        for scale in ("window", "day"):
            size = np.array([row[f"{scale}_rows"] for row in rows])

            def pooled(key: str, size: Array = size, rows: list[dict[str, float]] = rows) -> float:
                return float(np.average([row[key] for row in rows], weights=size))

            print(f"| next {scale} | W1 | MMD | mean stance MSE | W1 against renewed | runs won |")
            print("|---|---|---|---|---|---|")
            names = [key.split(":")[1] for key in rows[0] if key.startswith(f"{scale}_w1:")]
            for name in names:
                value = pooled(f"{scale}_w1:{name}")
                base = pooled(f"{scale}_w1:renewed")
                won = sum(row[f"{scale}_w1:{name}"] < row[f"{scale}_w1:renewed"] for row in rows)
                print(
                    f"| {name} | {value:.4f} | {pooled(f'{scale}_mmd:{name}'):.4f} | "
                    f"{pooled(f'{scale}_mean:{name}'):.5f} | {(1 - value / base) * 100:+.1f}% | "
                    f"{won}/{len(rows)} |"
                )
            print()


if __name__ == "__main__":
    main()
