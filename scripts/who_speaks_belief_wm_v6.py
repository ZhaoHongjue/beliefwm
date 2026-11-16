"""Can the encoder be made necessary for a stance forecast? Two tests on the dumped daily series.

Reads the files written by ``scripts/run_belief_wm_v6.py --dump``.

``--target stance`` (what is said): the day's LLM stance histogram when no
stance score exists after the training period. Each prototype keeps the
histogram of its training days and the composition mixes them; the only other
forecast that needs no later score is the training histogram.

``--target person`` (who speaks): the histogram of the speakers' usual stance,
a user's mean LLM stance on the training days (the day itself left out). Each
prototype has a fixed histogram of its people, so every change of the forecast
comes from the composition. Baselines: the training histogram, persistence and
a filter of the target's own history (these two need the test days' targets).

The composition is the model's day-ahead forecast, the daily reversion's,
the day's own (``today``) or the one that came (``tomorrow``, a bound).

    scripts/run_belief_wm_v6_folds.sh h8_main "0" --dump outputs/v6/days
    uv run python scripts/who_speaks_belief_wm_v6.py --target person outputs/v6/days/h8_main
"""

from __future__ import annotations

import argparse
import glob

import numpy as np
from numpy.typing import NDArray

from beliefwm.v6.stance import DECAYS, PSEUDO_COUNTS, filtered, wasserstein

Array = NDArray[np.float64]


def shares(counts: Array, axis: int = -1) -> Array:
    """Counts as shares along an axis."""
    return counts / np.clip(counts.sum(axis=axis, keepdims=True), 1e-12, None)


def run(path: str, target: str) -> tuple[dict[str, float], int, float]:
    """W1 of every forecast of one run, its test days and the share of slots in the target."""
    data = np.load(path)
    counts = data["person_train_classes" if target == "person" else "stance_classes"]
    composition, train, test, weight = (data[k] for k in ("composition", "train", "test", "weight"))
    seen = np.union1d(train, train + 1)
    goal = shares(counts.sum(axis=2))
    usual = shares(counts[seen].sum(axis=(0, 2)))
    people = shares(counts[seen].sum(axis=0), axis=0)  # (bins, K): each prototype's histogram
    scored = shares(counts.sum(axis=1))  # the composition of the slots the target holds
    cover = float("nan")
    if target == "person":
        slots = data["person_classes"].sum(axis=(1, 2)) / np.clip(data["person_cover"], 1e-9, None)
        held = counts.sum(axis=(1, 2))[test + 1] / np.clip(slots[test + 1], 1, None)
        cover = float(held.mean())
    made = {
        "training histogram": np.repeat(usual[None], len(test), axis=0),
        "prototypes x mean composition": np.repeat(
            (shares(composition[seen].mean(axis=0)[None]) @ people.T), len(test), axis=0
        ),
        "prototypes x today's composition": scored[test] @ people.T,
        "prototypes x reversion forecast": data["forecast_reversion"][test] @ people.T,
        "prototypes x model forecast": data["forecast_model"][test] @ people.T,
        "prototypes x tomorrow's composition (bound)": scored[test + 1] @ people.T,
        "[needs test targets] persistence": goal[test],
    }
    crowd = counts.sum(axis=2, keepdims=True)
    best: tuple[float, Array] | None = None
    for decay in DECAYS:
        for pseudo in PSEUDO_COUNTS:
            state = filtered(crowd, usual[:, None], decay, pseudo)[:, :, 0]
            forecast = usual + decay * (state - usual)
            error = float(
                np.average(wasserstein(goal[train + 1], forecast[train]), weights=weight[train])
            )
            if best is None or error < best[0]:
                best = (error, forecast)
    assert best is not None
    made["[needs test targets] filter of its own history"] = best[1][test]
    errors = {
        name: float(np.average(wasserstein(goal[test + 1], forecast), weights=weight[test]))
        for name, forecast in made.items()
    }
    return errors, len(test), cover


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", nargs="+", help="path prefix of the dumped runs")
    parser.add_argument("--target", choices=["person", "stance"], default="person")
    args = parser.parse_args()
    for prefix in args.prefixes:
        runs = [run(path, args.target) for path in sorted(glob.glob(f"{prefix}_f*_s*.npz"))]
        if not runs:
            print(f"{prefix}: no dumps")
            continue
        days = [count for _, count, _ in runs]
        names = list(runs[0][0])
        pooled = {n: float(np.average([e[n] for e, _, _ in runs], weights=days)) for n in names}
        base = pooled["training histogram"]
        cover = float(np.mean([c for _, _, c in runs]))
        print(f"\n{prefix}: {len(runs)} runs, target {args.target}")
        if args.target == "person":
            print(f"{cover:.0%} of a test day's slots have a usual stance\n")
        print("| forecast | W1 | against the training histogram | runs won |")
        print("|---|---|---|---|")
        for name in names:
            won = sum(errors[name] < errors["training histogram"] for errors, _, _ in runs)
            gain = 100 * (1 - pooled[name] / base)
            print(f"| {name} | {pooled[name]:.4f} | {gain:+.1f}% | {won}/{len(runs)} |")


if __name__ == "__main__":
    main()
