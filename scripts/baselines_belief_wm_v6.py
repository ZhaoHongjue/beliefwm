"""Day-ahead forecasts of the composition by time-series baselines, on the dumped daily series.

Reads the files written by ``scripts/run_belief_wm_v6.py --dump`` (one per fold
and seed) and scores, on the same test days as the model:

* ``exp. smoothing``: an exponentially weighted mean of the days so far;
* ``smoothing+reversion``: the same state, decaying toward the training mean
  (a filter on days that does not know the number of users);
* ``VAR(1), ridge``: a full matrix from one day to the next;
* ``mean of last 7 days``;
* ``GRU (7 days)``: a small recurrent network on the last week;

beside the model and the three baselines already in the files. Everything is
fitted on the training days of the fold, in centred log-ratio coordinates, by
the KL divergence the forecasts are scored with.

    scripts/run_belief_wm_v6_folds.sh s_main "0 1 2" --dump outputs/v6/days
    uv run python scripts/baselines_belief_wm_v6.py outputs/v6/days/s_main
"""

from __future__ import annotations

import argparse
import glob

import numpy as np
import torch
from numpy.typing import NDArray

from beliefwm.v6.evaluate import kl_rows

Array = NDArray[np.float64]
Rows = NDArray[np.int64]
RATES = (0.2, 0.35, 0.5, 0.7, 0.85, 1.0)
KEPT = (0.3, 0.5, 0.7, 0.85, 0.95, 1.0)
RIDGES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
WEEK = 7


def centred_log(share: Array) -> Array:
    """Centred log-ratio coordinates of compositions."""
    logs = np.log(np.clip(share, 1e-9, None))
    return logs - logs.mean(axis=1, keepdims=True)


def softmax(values: Array) -> Array:
    """Compositions of centred log-ratio coordinates."""
    lifted = np.exp(values - values.max(axis=1, keepdims=True))
    return lifted / lifted.sum(axis=1, keepdims=True)


def score(composition: Array, forecast: Array, rows: Rows, weight: Array) -> float:
    """Weighted KL of the forecasts made on ``rows`` from the days after them."""
    return float(np.average(kl_rows(composition[rows + 1], forecast[rows]), weights=weight[rows]))


def smoothed(coordinates: Array, usual: Array, rate: float, kept: float) -> Array:
    """Forecast of every next day from a smoothed deviation from the usual composition."""
    state = np.zeros(coordinates.shape[1])
    out = np.zeros_like(coordinates)
    for day in range(coordinates.shape[0]):
        state = (1 - rate) * kept * state + rate * (coordinates[day] - usual)
        out[day] = state
    return softmax(usual + kept * out)[:-1]


def autoregression(coordinates: Array, usual: Array, rows: Rows, ridge: float) -> Array:
    """Forecast of every next day by a ridge VAR(1) fitted on ``rows``."""
    now, later = coordinates[rows] - usual, coordinates[rows + 1] - usual
    matrix = np.linalg.solve(now.T @ now + ridge * np.eye(now.shape[1]), now.T @ later)
    return softmax(usual + (coordinates - usual) @ matrix)[:-1]


def recurrent(coordinates: Array, users: Array, train: Rows, seed: int) -> Array:
    """Forecast of every next day by a GRU on the last week, stopped on the end of training."""
    torch.manual_seed(seed)
    volume = np.log(users) - np.log(users[train]).mean()
    features = np.concatenate([coordinates, volume[:, None]], axis=1)
    width = coordinates.shape[1]

    def weeks(rows: Rows) -> tuple[torch.Tensor, Rows]:
        rows = rows[rows >= WEEK - 1]
        stack = np.stack([features[row - WEEK + 1 : row + 1] for row in rows])
        return torch.tensor(stack, dtype=torch.float32), rows

    network = torch.nn.GRU(features.shape[1], 16, batch_first=True)
    head = torch.nn.Linear(16, width)
    parts = [*network.parameters(), *head.parameters()]
    optimizer = torch.optim.Adam(parts, lr=3e-3, weight_decay=1e-3)
    split = int(0.8 * len(train))

    def loss(rows: Rows) -> torch.Tensor:
        inputs, kept = weeks(rows)
        goal = torch.tensor(softmax(coordinates[kept + 1]), dtype=torch.float32)
        logits = head(network(inputs)[0][:, -1])
        return -(goal * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()

    best, saved = float("inf"), [network.state_dict(), head.state_dict()]
    for step in range(400):
        optimizer.zero_grad()
        loss(train[:split]).backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        if step % 10 == 0:
            with torch.no_grad():
                held = float(loss(train[split:]))
            if held < best:
                best = held
                saved = [
                    {name: value.clone() for name, value in module.state_dict().items()}
                    for module in (network, head)
                ]
    network.load_state_dict(saved[0])
    head.load_state_dict(saved[1])
    out = np.full((coordinates.shape[0] - 1, width), 1.0 / width)
    with torch.no_grad():
        inputs, kept = weeks(np.arange(WEEK - 1, coordinates.shape[0] - 1))
        out[kept] = torch.softmax(head(network(inputs)[0][:, -1]), dim=1).numpy()
    return out


def forecasts(path: str) -> tuple[dict[str, Array], Array, Rows, Array]:
    """Every forecast of one run, with what scores them."""
    data = np.load(path)
    composition, users = data["composition"], data["users"].astype(np.float64)
    train, test, weight = data["train"], data["test"], data["weight"]
    coordinates = centred_log(composition)
    usual = coordinates[np.union1d(train, train + 1)].mean(axis=0)
    out = {name: data[f"forecast_{name}"] for name in ("model", "persistence", "reversion", "mean")}

    def fit(rate: float, kept: float) -> float:
        return score(composition, smoothed(coordinates, usual, rate, kept), train, weight)

    rate, kept = min(((rate, kept) for rate in RATES for kept in KEPT), key=lambda p: fit(*p))
    out["smoothing+reversion"] = smoothed(coordinates, usual, rate, kept)
    rate = min(RATES, key=lambda rate: fit(rate, 1.0))
    out["exp. smoothing"] = smoothed(coordinates, usual, rate, 1.0)
    split = int(0.8 * len(train))
    ridge = min(
        RIDGES,
        key=lambda ridge: score(
            composition,
            autoregression(coordinates, usual, train[:split], ridge),
            train[split:],
            weight,
        ),
    )
    out["VAR(1), ridge"] = autoregression(coordinates, usual, train, ridge)
    out["mean of last 7 days"] = np.stack(
        [
            composition[max(0, day - WEEK + 1) : day + 1].mean(axis=0)
            for day in range(len(users) - 1)
        ]
    )
    out["GRU (7 days)"] = np.mean(
        [recurrent(coordinates, users, train, seed) for seed in range(3)], axis=0
    )
    return out, composition, test, weight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", nargs="+", help="path prefix of the dumped runs")
    args = parser.parse_args()
    for prefix in args.prefixes:
        paths = sorted(glob.glob(f"{prefix}_f*_s*.npz"))
        scores: dict[str, list[tuple[float, int]]] = {}
        for path in paths:
            made, composition, test, weight = forecasts(path)
            for name, forecast in made.items():
                scores.setdefault(name, []).append(
                    (score(composition, forecast, test, weight), len(test))
                )
        pooled = {
            name: float(np.average([s for s, _ in runs], weights=[n for _, n in runs]))
            for name, runs in scores.items()
        }
        print(f"\n{prefix}: {len(paths)} runs\n")
        print("| forecast | day-ahead KL | the model is better by | runs the model wins |")
        print("|---|---|---|---|")
        for name, value in sorted(pooled.items(), key=lambda pair: pair[1]):
            won = sum(m < b for (m, _), (b, _) in zip(scores["model"], scores[name], strict=True))
            gain = 100 * (1 - pooled["model"] / value)
            print(f"| {name} | {value:.5f} | {gain:+.1f}% | {won}/{len(paths)} |")


if __name__ == "__main__":
    main()
