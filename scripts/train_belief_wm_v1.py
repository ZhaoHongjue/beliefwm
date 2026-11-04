"""Train a BeliefWMv1 on one dataset and save it.

The dataset's posts are cut into windows; the model trains on the first
``--train-fraction`` of the steps (all of them by default) and is written with
its per-epoch losses to the output directory.

Example (texasgun's first fold, the recipe defaults, on GPU 1):

    uv run python scripts/train_belief_wm_v1.py --dataset texasgun \\
        --train-fraction 0.5 --device cuda:1 --out outputs/belief_wm_v1/texasgun-fold0
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path

from beliefwm.data.catalog import get_dataset, utc_date
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.module.encoder import EncoderConfig
from beliefwm.train.config import TrainConfig
from beliefwm.train.saving import save_model
from beliefwm.train.trainer import train
from beliefwm.train.windows import DEFAULT_MIN_USERS, WindowIndex

logger = logging.getLogger("train_belief_wm_v1")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line options; unset model and training options keep the recipe defaults."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, help="Dataset name from the catalog.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--window", default="3h", help="Window width (default: 3h).")
    parser.add_argument("--min-users", type=int, default=DEFAULT_MIN_USERS)
    parser.add_argument(
        "--since",
        type=utc_date,
        default=None,
        metavar="YYYY-MM-DD",
        help="Drop posts before this UTC date (ruwar: 2022-01-01).",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Share of steps to train on, from the start.",
    )
    parser.add_argument("--belief-dim", type=int, default=None)
    parser.add_argument("--prediction-slices", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stride-mix", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Train and save; returns the process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    if not 0.0 < args.train_fraction <= 1.0:
        logger.error("--train-fraction must lie in (0, 1], got %s", args.train_fraction)
        return 1
    spec = get_dataset(args.dataset)
    index = WindowIndex.from_store(
        EmbeddingStore.load(spec.embeddings_dir()),
        args.window,
        min_users=args.min_users,
        since=args.since,
    )
    steps = index.steps()
    used = steps[: int(steps.size * args.train_fraction)]
    logger.info(
        "%s: %d windows of %s, %d steps, training on the first %d",
        spec.name,
        index.num_windows,
        args.window,
        steps.size,
        used.size,
    )

    model_config = BeliefWMv1Config()
    if args.belief_dim is not None:
        model_config = replace(model_config, encoder=EncoderConfig(belief_dim=args.belief_dim))
    if args.prediction_slices is not None:
        model_config = replace(model_config, prediction_slices=args.prediction_slices)
    train_config = TrainConfig(seed=args.seed, device=args.device)
    if args.epochs is not None:
        train_config = replace(train_config, epochs=args.epochs)
    if args.stride_mix is not None:
        train_config = replace(train_config, stride_mix=tuple(args.stride_mix))

    result = train(model_config, index, used, train_config)
    args.out.mkdir(parents=True, exist_ok=True)
    save_model(result.model, args.out / "model.pt")
    record = {
        "dataset": spec.name,
        "window": args.window,
        "since": None if args.since is None else args.since.date().isoformat(),
        "min_users": args.min_users,
        "windows": index.num_windows,
        "steps": int(steps.size),
        "train_steps": int(used.size),
        "model": asdict(model_config),
        "train": asdict(train_config),
        "history": [asdict(epoch) for epoch in result.history],
    }
    (args.out / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    logger.info("Saved %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
