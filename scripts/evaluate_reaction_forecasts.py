"""Two forecasting checks of a trained belief map against an external item score.

    uv run python scripts/evaluate_reaction_forecasts.py \
        --tables outputs/reactions/uk_liz_truss/tables \
        --positions outputs/reactions/uk_liz_truss/belief_map/positions.npz \
        --scores outputs/reactions/uk_liz_truss/llm_stance.npy --start 1654041600

``--scores`` is one number per item (NaN when the item has none), for example an
LLM stance; it is used for scoring only. The script logs

* tomorrow's make-up of the active crowd (classes are terciles of the score):
  persistence, reversion to the mean, and the map's regions each following a
  count equation;
* the audience of tweets posted after the cut (the mean prior score of their
  retweeters): Pearson correlation of the prediction from the tweet's position
  on the map, from the tweet's own score, and from its author's earlier audiences.

Train the map with ``--until`` set to the cut this script logs (pass the same value as
``--cut``): a map that saw the test period's retweets has already been told the audiences.
The regions still use each user's position over the whole corpus, which favours the map.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.reactions.activation import regions
from beliefwm.reactions.audience import (
    audience_mean,
    author_history,
    neighbour_readout,
    user_prior,
)
from beliefwm.reactions.composition import (
    cells_forecast,
    reversion_forecast,
    score_forecast,
    user_days,
)
from beliefwm.reactions.tables import RETWEET, RETWEET_UNTIMED, ReactionTables

DAY: Final = 86400.0
logger = logging.getLogger("evaluate_reaction_forecasts")
Array = NDArray[np.float64]


def _pearson(predicted: Array, actual: Array) -> float:
    return float(np.corrcoef(predicted, actual)[0, 1])


def composition(
    user: NDArray[np.int64],
    day: NDArray[np.int64],
    score: Array,
    place: Array,
    cells: int,
    cut: int,
) -> None:
    """Log the errors of the forecasts of tomorrow's class counts from day ``cut`` on."""
    rows = user_days(user, day, score, cut_day=cut)
    test = np.arange(cut, rows.counts.shape[0] - 1)
    cell = regions(place, cells)[rows.user]
    forecasts = {
        "persistence": rows.counts,
        "reversion": reversion_forecast(rows.counts, first_test=cut),
        "map regions": cells_forecast(rows, cell, first_test=cut),
    }
    logger.info("tomorrow's class counts, %d test days (total / volume / share):", test.size)
    for name, forecast in forecasts.items():
        errors = score_forecast(forecast, rows.counts, test)
        logger.info(
            "  %-12s %.5f / %.5f / %.6f", name, errors["total"], errors["volume"], errors["share"]
        )


def audiences(
    tables: ReactionTables, keep: NDArray[np.bool_], score: Array, items: Array, cut: float
) -> None:
    """Log how well the audience of tweets posted after ``cut`` is predicted from earlier ones."""
    user, item, time = tables.event_user[keep], tables.event_item[keep], tables.event_time[keep]
    early = time < cut
    prior = user_prior(user[early], item[early], score, tables.num_users)
    before = audience_mean(user[early], item[early], prior, tables.num_items)
    after = audience_mean(user[~early], item[~early], prior, tables.num_items)
    old = np.isfinite(before) & (tables.item_time < cut)
    new = np.isfinite(after) & (tables.item_time >= cut)
    by_map = np.full(tables.num_items, np.nan)
    by_map[new] = neighbour_readout(items[old], before[old], items[new])
    scored = new & np.isfinite(score)
    history = author_history(tables.item_author, before, old)
    known = new & np.isfinite(history)
    results = {
        "position on the map": (by_map, new),
        "tweet's own score": (score, scored),
        "map, same scored tweets": (by_map, scored),
        "author's earlier audiences": (history, known),
        "map, same known authors": (by_map, known),
        "map, new authors": (by_map, new & ~known),
    }
    logger.info("audience of %d new tweets from %d earlier ones (Pearson r):", new.sum(), old.sum())
    for name, (predicted, rows) in results.items():
        logger.info(
            "  %-28s %.3f (%d tweets)", name, _pearson(predicted[rows], after[rows]), rows.sum()
        )


def main() -> int:
    """Load the tables, the map and the scores, then run both checks."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True, help="positions.npz of the map")
    parser.add_argument("--scores", type=Path, required=True, help="(items,) .npy, NaN = none")
    parser.add_argument("--start", type=float, required=True, help="time of day 0 (unix)")
    parser.add_argument("--language", default="en", help="keep items in this language")
    parser.add_argument("--cells", type=int, default=8, help="regions of the map")
    parser.add_argument(
        "--cut", type=float, default=None, help="unix time the test period starts at; the map "
        "must not have seen later events (default: after 60%% of the events, which is logged)",
    )  # fmt: skip
    args = parser.parse_args()

    tables = ReactionTables.load(args.tables)
    saved = np.load(args.positions)
    score = np.load(args.scores).astype(np.float64)
    if score.shape != (tables.num_items,):
        logger.error("%s scores for %d items", score.shape, tables.num_items)
        return 1
    keep = np.isin(tables.event_kind, (RETWEET, RETWEET_UNTIMED))
    keep &= tables.event_time >= args.start
    if args.language:
        keep &= tables.item_language[tables.event_item] == args.language
    time = tables.event_time[keep]
    cut = float(np.quantile(time, 0.6)) if args.cut is None else float(args.cut)
    cut = args.start + DAY * ((cut - args.start) // DAY)
    logger.info("test period starts at %.0f", cut)
    composition(
        tables.event_user[keep],
        ((time - args.start) // DAY).astype(np.int64),
        score[tables.event_item[keep]],
        saved["users"].astype(np.float64),
        args.cells,
        int((cut - args.start) // DAY),
    )
    audiences(tables, keep, score, saved["items"].astype(np.float64), cut)
    return 0


if __name__ == "__main__":
    sys.exit(main())
