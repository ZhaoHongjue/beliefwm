"""Write the report of a model saved by ``scripts/run_belief_wm_v6.py --save``."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from beliefwm.v6.data import PERIODS, load_corpus
from beliefwm.v6.model import BeliefWMv6, V6Config
from beliefwm.v6.report import LANDMARKS, write_report

directory = Path(sys.argv[1])
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
saved = torch.load(directory / "model.pt", weights_only=False)
args = saved["args"]
dataset = args.get("dataset", "uk_liz_truss")
corpus = load_corpus(
    Path("outputs/reactions") / dataset,
    start=PERIODS[dataset][0],
    center_before_day=args["cut"],
    hours=args["hours"],
    untimed=args.get("untimed", False),
    device=DEVICE,
)
fields = V6Config.__dataclass_fields__
model = BeliefWMv6(V6Config(**{k: v for k, v in saved["config"].items() if k in fields})).to(DEVICE)
model.load_state_dict(saved["model"], strict=False)
model.eval()
picture = write_report(
    model,
    corpus,
    directory / "report",
    cut_day=args["cut"],
    min_users=max(30, 200 * args["hours"] // 24),
    landmarks=LANDMARKS[dataset],
    title=f"BeliefWMv6 on {dataset}",
    notes=f"Trained on days before day {args['cut']}; {args['hours']}-hour windows.",
)
print("stance by prototype:", [round(float(picture.stance[k]), 2) for k in picture.order])
print("camp lift:")
print(picture.camp_lift[:, picture.order].round(1))
print("camp sizes", picture.camp_size)
