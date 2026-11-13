"""Measure how beliefs move on a trained belief map.

    uv run python scripts/measure_belief_dynamics.py \
        --tables outputs/reactions/uk_liz_truss/tables \
        --positions outputs/reactions/uk_liz_truss/belief_map/positions.npz \
        --start 1654041600

Prints four things, the first three on the map's main axis: how much of the period-to-period
change of the active crowd is selection (who speaks) rather than conversion (the
same people moved), how fast one person drifts away from themselves, which
predictor of a person's next period is best, and whether a surge of one region of
the map raises its own members' chance of speaking tomorrow beyond what the total
surge does. The regions use every user's position over the whole corpus, which
favours finding a region effect.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import numpy as np

from beliefwm.reactions.activation import activation_test, candidates, regions
from beliefwm.reactions.dynamics import (
    mobilisation_split,
    period_means,
    semivariogram,
    variance_shares,
)
from beliefwm.reactions.individual import compare_predictors, item_noise, main_axis
from beliefwm.reactions.tables import RETWEET, RETWEET_UNTIMED, ReactionTables

DAY: Final = 86400.0
BOOTSTRAPS: Final = 2000
logger = logging.getLogger("measure_belief_dynamics")


def main() -> int:
    """Load the tables and the map, then log the three measurements."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True, help="positions.npz of the map")
    parser.add_argument("--start", type=float, required=True, help="time of period 0 (unix)")
    parser.add_argument("--days", type=int, default=7, help="length of a period")
    parser.add_argument("--language", default="en", help="keep items in this language")
    parser.add_argument("--min-retweets", type=int, default=5, help="users defining the axis")
    parser.add_argument(
        "--timed-only", action="store_true", help="drop retweets stamped with the item's time"
    )
    parser.add_argument("--regions", type=int, default=8, help="regions of the activation test")
    args = parser.parse_args()

    tables = ReactionTables.load(args.tables)
    saved = np.load(args.positions)
    kinds = (RETWEET,) if args.timed_only else (RETWEET, RETWEET_UNTIMED)
    keep = np.isin(tables.event_kind, kinds)
    keep &= tables.event_time >= args.start
    if args.language:
        keep &= tables.item_language[tables.event_item] == args.language
    anchors = saved["users"][saved["user_retweets"] >= args.min_retweets].astype(np.float64)
    position = main_axis(saved["items"].astype(np.float64), anchors)[tables.event_item[keep]]
    user = tables.event_user[keep]
    period = ((tables.event_time[keep] - args.start) // (args.days * DAY)).astype(np.int64)
    means = period_means(user, period, position)

    changes = mobilisation_split(means)
    selection, conversion = variance_shares(changes)
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(changes), (BOOTSTRAPS, len(changes)))
    boot = [variance_shares([changes[i] for i in pick])[0] for pick in picks]
    low, high = np.percentile(boot, [2.5, 97.5])
    logger.info(
        "selection %.2f (95%% interval %.2f-%.2f), conversion %.2f, over %d period changes",
        selection, low, high, conversion, len(changes),
    )  # fmt: skip

    rows = semivariogram(means)
    if len(rows) < 2:
        logger.info("semivariogram: too few users active in two periods")
    else:
        between = float(means.mean[means.count >= 4].var())
        lags, pairs, values = (np.array(c, dtype=np.float64) for c in zip(*rows, strict=True))
        slope = float(np.polyfit(lags, values, 1, w=np.sqrt(pairs))[0])
        logger.info(
            "semivariance %.4f at lag 1, %.4f at lag %d; slope %.2f%% of between-user variance",
            values[0], values[-1], int(lags[-1]), 100 * slope / between,
        )  # fmt: skip

    result = compare_predictors(means, noise=item_noise(user, period, position, means))
    logger.info(
        "next period, %d pairs, error above the floor of %.3f (drift %.4g, crowd pull %+.3f):",
        result.pairs, result.floor, result.drift, result.pull,
    )  # fmt: skip
    for name, error in result.errors.items():
        logger.info("  %-16s %.3f", name, error)

    members = np.flatnonzero(saved["user_retweets"] >= args.min_retweets)
    region = np.full(tables.num_users, -1, dtype=np.int64)
    region[members] = regions(saved["users"][members].astype(np.float64), args.regions)
    placed = region[user] >= 0
    compact = np.cumsum(region >= 0) - 1
    day = ((tables.event_time[keep][placed] - args.start) // DAY).astype(np.int64)
    rivals = candidates(compact[user[placed]], day, region[members])
    cut_day = int(np.quantile(day, 0.6))
    losses = activation_test(rivals, cut_day=cut_day, num_regions=args.regions)
    logger.info("active tomorrow? log loss on days from %d on, %d users:", cut_day, members.size)
    for name, loss in losses.items():
        logger.info("  %-16s %.5f", name, loss)
    return 0


if __name__ == "__main__":
    sys.exit(main())
