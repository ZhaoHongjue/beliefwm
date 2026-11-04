"""Score BeliefWMv1 against the classical baselines on one dataset.

Every fold trains a new model on its training steps (cached under
``<out>/checkpoints/seed<k>``, so a rerun only re-scores), and every forecaster is
scored one step ahead and in 24-window free runs. Writes ``<out>/report.json`` and
logs a table.

Example (texasgun, three seeds, on GPU 1):

    uv run python scripts/evaluate_belief_wm_v1.py --dataset texasgun \\
        --seeds 0 1 2 --device cuda:1 --out outputs/evaluation/texasgun

ruwar uses 6-hour windows from 2022-01-01 and its own recipe (24-dimensional
beliefs, 384 slices, stride 1):

    uv run python scripts/evaluate_belief_wm_v1.py --dataset ruwar --window 6h \\
        --since 2022-01-01 --belief-dim 24 --prediction-slices 384 --stride-mix 1 \\
        --seeds 0 --device cuda:1 --out outputs/evaluation/ruwar
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from beliefwm.baselines.arima import ArimaBaseline
from beliefwm.baselines.constant import ConstantBaseline
from beliefwm.baselines.noisy_voter import NoisyVoterBaseline
from beliefwm.baselines.persistence import PersistenceBaseline
from beliefwm.data.catalog import get_dataset, utc_date
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.evaluation.folds import DEFAULT_FOLDS, DEFAULT_MAX_ORIGINS
from beliefwm.evaluation.forecaster import Forecaster
from beliefwm.evaluation.harness import DEFAULT_HORIZON, ModelScore, evaluate_model
from beliefwm.evaluation.report import model_dict, score_table
from beliefwm.evaluation.reversion import ReversionBaseline
from beliefwm.evaluation.world_model import (
    CurrentStateForecaster,
    TrainedModels,
    WorldModelForecaster,
    WorldModelRuns,
)
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.module.encoder import EncoderConfig
from beliefwm.population.load import load_post_stances, load_series
from beliefwm.train.config import TrainConfig
from beliefwm.train.windows import DEFAULT_MIN_USERS, WindowIndex

logger = logging.getLogger("evaluate_belief_wm_v1")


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
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--belief-dim", type=int, default=None)
    parser.add_argument("--prediction-slices", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stride-mix", type=int, nargs="+", default=None)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--max-origins", type=int, default=DEFAULT_MAX_ORIGINS)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def configs(args: argparse.Namespace) -> tuple[BeliefWMv1Config, TrainConfig]:
    """The model and training configuration the options ask for."""
    model_config = BeliefWMv1Config()
    if args.belief_dim is not None:
        model_config = replace(model_config, encoder=EncoderConfig(belief_dim=args.belief_dim))
    if args.prediction_slices is not None:
        model_config = replace(model_config, prediction_slices=args.prediction_slices)
    train_config = TrainConfig(device=args.device)
    if args.epochs is not None:
        train_config = replace(train_config, epochs=args.epochs)
    if args.stride_mix is not None:
        train_config = replace(train_config, stride_mix=tuple(args.stride_mix))
    return model_config, train_config


def main(argv: list[str] | None = None) -> int:
    """Evaluate and write the report; returns the process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    spec = get_dataset(args.dataset)
    series = load_series(spec, args.window, min_users=args.min_users, since=args.since)
    index = WindowIndex.from_store(
        EmbeddingStore.load(spec.embeddings_dir()),
        args.window,
        min_users=args.min_users,
        since=args.since,
    )
    stances = load_post_stances(spec, since=args.since)
    model_config, train_config = configs(args)
    scoring = {"folds": args.folds, "horizon": args.horizon, "max_origins": args.max_origins}
    logger.info("%s: %s", spec.name, json.dumps(series.summary()))

    classical = [
        ConstantBaseline(),
        PersistenceBaseline(),
        ArimaBaseline(),
        NoisyVoterBaseline(),
        ReversionBaseline(),
    ]
    baselines = [evaluate_model(model, series, **scoring) for model in classical]
    seeds: dict[str, list[ModelScore]] = {}
    for seed in args.seeds:
        seeded = replace(train_config, seed=seed)
        cache = args.out / "checkpoints" / f"seed{seed}"
        source = TrainedModels(index, model_config, seeded, cache)
        runs = WorldModelRuns(source, index, series, stances)
        learned: list[Forecaster] = [
            CurrentStateForecaster(runs),
            WorldModelForecaster(runs, seed=seed),
        ]
        seeds[str(seed)] = [evaluate_model(model, series, **scoring) for model in learned]
        logger.info("seed %d\n%s", seed, score_table([*baselines, *seeds[str(seed)]]))

    report: dict[str, Any] = {
        "dataset": spec.name,
        "window": args.window,
        "since": None if args.since is None else args.since.date().isoformat(),
        "series": series.summary(),
        "scoring": scoring,
        "model": asdict(model_config),
        "train": asdict(train_config),
        "baselines": [model_dict(score) for score in baselines],
        "seeds": {seed: [model_dict(score) for score in scores] for seed, scores in seeds.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %s", args.out / "report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
