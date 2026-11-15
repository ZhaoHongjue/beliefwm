"""Do single users change their stance, beyond what a shuffle of their own retweets gives?

For every fortnight boundary: the users with at least ``--min`` timed retweets
that carry an LLM stance in the 14 days before it and in the 14 days after it.
A user's shift is the difference of the two mean stances. It is compared with
40 random splits of the same retweets into the same sizes; a user "moves" when
the shift is beyond the 95th percentile of their own shuffles, which 5% of the
users do when nobody moves.

    uv run python scripts/drift_belief_wm_v6.py --dataset ruwar
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from beliefwm.reactions.tables import RETWEET, ReactionTables
from beliefwm.v6.data import PERIODS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(PERIODS), default="uk_liz_truss")
    parser.add_argument("--span", type=int, default=14, help="days on each side")
    parser.add_argument("--min", type=int, default=8, help="scored retweets on each side")
    parser.add_argument("--shuffles", type=int, default=40)
    args = parser.parse_args()
    start, days = PERIODS[args.dataset]
    directory = Path("outputs/reactions") / args.dataset
    tables = ReactionTables.load(directory / "tables")
    stance = np.load(directory / "llm_stance.npy").astype(np.float64)
    timed = tables.event_kind == RETWEET
    user, item = tables.event_user[timed], tables.event_item[timed]
    day = (tables.event_time[timed] - start) / 86400
    scored = ~np.isnan(stance[item])
    user, day, value = user[scored], day[scored], stance[item][scored]
    rng = np.random.default_rng(0)
    users_all = movers_all = 0
    for cut in range(args.span, days - args.span + 1, args.span):
        before = (day >= cut - args.span) & (day < cut)
        after = (day >= cut) & (day < cut + args.span)
        enough = (np.bincount(user[before], minlength=tables.num_users) >= args.min) & (
            np.bincount(user[after], minlength=tables.num_users) >= args.min
        )
        kept = (before | after) & enough[user]
        if enough.sum() < 30:
            continue
        order = np.argsort(user[kept], kind="stable")
        ordered, values, late = user[kept][order], value[kept][order], after[kept][order]
        bounds = np.flatnonzero(np.diff(ordered)) + 1
        movers, shifts, shuffled = 0, [], []
        for own, later in zip(np.split(values, bounds), np.split(late, bounds), strict=True):
            shift = abs(own[later].mean() - own[~later].mean())
            size = int(later.sum())
            null = np.empty(args.shuffles)
            for draw in range(args.shuffles):
                mixed = own[rng.permutation(own.size)]
                null[draw] = abs(mixed[:size].mean() - mixed[size:].mean())
            movers += int(shift > np.quantile(null, 0.95))
            shifts.append(shift)
            shuffled.append(np.median(null))
        count = int(enough.sum())
        users_all += count
        movers_all += movers
        print(
            f"day {cut:3d}: {count:5d} users, {movers / count:5.1%} move, "
            f"median shift {np.median(shifts):.3f} (shuffled {np.median(shuffled):.3f})"
        )
    if users_all:
        print(f"all: {users_all} users, {movers_all / users_all:.1%} move (5% when nobody does)")
    else:
        print("no boundary with 30 users that have enough timed retweets on both sides")


if __name__ == "__main__":
    main()
