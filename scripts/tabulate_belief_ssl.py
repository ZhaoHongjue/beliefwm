"""Pool the scores of run_belief_ssl.py runs: tabulate_belief_ssl.py <tag prefix> ..."""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = [
    "user_r2_pre",
    "user_r2_post",
    "same_user_gap_post",
    "half_cosine_same",
    "half_cosine_other",
    "topic_share_of_belief",
    "item_stance_r2_within_topic",
    "effective_rank",
    "coordinate_std",
    "zero_share",
]


def main() -> None:
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for prefix in sys.argv[1:]:
        for path in sorted(Path("outputs/ssl/logs").glob(f"{prefix}*.json")):
            text = path.read_text().strip()
            if text:
                groups[re.sub(r"_f\d+_s\d+$", "", path.stem)].append(json.loads(text))
    print("| run | n | " + " | ".join(KEYS) + " |")
    print("|" + "---|" * (len(KEYS) + 2))
    for name, rows in groups.items():
        cells = [f"{np.mean([row[key] for row in rows]):.3f}" for key in KEYS]
        print(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
