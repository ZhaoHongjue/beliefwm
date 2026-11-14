"""Write the report of a saved BeliefWMv6 (a directory with model.pt from scripts/v6_dev.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from beliefwm.v6.data import load_corpus
from beliefwm.v6.model import BeliefWMv6, V6Config
from beliefwm.v6.report import write_report

T0 = 1654041600.0
directory = Path(sys.argv[1])
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
saved = torch.load(directory / "model.pt", weights_only=False)
args = saved["args"]
corpus = load_corpus(
    Path("outputs/reactions/uk_liz_truss"),
    start=T0,
    center_before_day=args["cut"],
    hours=args["hours"],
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
    title="BeliefWMv6 on uk_liz_truss",
    notes=f"Trained on days before day {args['cut']}; {args['hours']}-hour windows.",
)
print("stance by prototype:", [round(float(picture.stance[k]), 2) for k in picture.order])
print("camp lift:")
print(picture.camp_lift[:, picture.order].round(1))
print("camp sizes", picture.camp_size)
