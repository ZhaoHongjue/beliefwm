"""Pool the fold runs of scripts/run_belief_wm_v6_folds.sh into two Markdown tables.

    uv run python scripts/tabulate_belief_wm_v6.py main no_person ...

A name is pooled over its five folds (day-ahead errors weighted by each fold's
test days) and then averaged over its seeds; names with an incomplete seed are
shown as not run.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

LOGS = Path("outputs/v6/logs")


def pooled(name: str) -> tuple[dict[str, tuple[float, float]], int]:
    """Mean and seed spread of every score of a name, and its number of complete seeds."""
    seeds: dict[int, list[dict[str, float]]] = {}
    for path in LOGS.glob(f"{name}_f*_s*.json"):
        match = re.fullmatch(rf"{re.escape(name)}_f\d+_s(\d+)\.json", path.name)
        text = path.read_text().strip()
        if match and text:
            seeds.setdefault(int(match.group(1)), []).append(json.loads(text))
    complete = [rows for rows in seeds.values() if len(rows) == 5]
    scores: dict[str, tuple[float, float]] = {}
    for key in complete[0][0] if complete else []:
        # scores that not every fold reports (a model without a predictor has no gain)
        if key == "tag" or any(key not in row for rows in complete for row in rows):
            continue
        weighted = key.startswith(("day_kl", "day_swd", "day_mmd", "kl_"))
        values = [
            np.average(
                [row[key] for row in rows],
                weights=[row["test_days"] for row in rows] if weighted else None,
            )
            for rows in complete
        ]
        scores[key] = (float(np.mean(values)), float(np.std(values)))
    return scores, len(complete)


def main() -> None:
    names = sys.argv[1:]
    print(
        "| Run | seeds | user stance R2 seen | unseen | same half (chance) | NMI with topics "
        "| stance inside topics | prototypes in use |\n|---|---|---|---|---|---|---|---|"
    )
    tables = {name: pooled(name) for name in names}
    for name, (scores, count) in tables.items():
        if not count:
            print(f"| {name} | 0 | not run |")
            continue
        print(
            f"| {name} | {count} | {scores['user_r2_proto_pre'][0]:.3f} "
            f"| {scores['user_r2_proto_post'][0]:.3f} | {scores['half_agree'][0]:.2f} "
            f"({scores['half_agree_chance'][0]:.2f}) | {scores['nmi_proto_topic'][0]:.3f} "
            f"| {scores['item_stance_eta2_within_topic'][0]:.3f} "
            f"| {scores['user_effective_protos'][0]:.1f} |"
        )
    print(
        "\n| Run | seeds | day-ahead KL | vs persistence | vs daily reversion | vs mean "
        "| next-window KL (persistence) |\n|---|---|---|---|---|---|---|"
    )
    for name, (scores, count) in tables.items():
        if not count:
            continue
        model, spread = scores["day_kl_model"]
        cells = [
            f"{1 - model / scores[key][0]:+.0%} ({scores[key][0]:.4f})"
            for key in ("day_kl_persistence", "day_kl_reversion", "day_kl_mean")
        ]
        error = f"{model:.4f}" + (f" ± {spread:.4f}" if count > 1 else "")
        print(
            f"| {name} | {count} | {error} | {' | '.join(cells)} "
            f"| {scores['kl_model'][0]:.4f} ({scores['kl_persistence'][0]:.4f}) |"
        )


if __name__ == "__main__":
    main()
