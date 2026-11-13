"""Score BeliefWMv4 and the news on one dataset: who shows up, by class.

For every news arm (``none``, ``reaction``, ``placebo``) and seed, every fold
trains a new BeliefWMv4 (cached under ``<out>/checkpoints/<arm>/seed<k>``); the
gate decides on each fold's training steps whether the news may act. Scores the
held-out ``log(1 + n_c)`` of every class against persistence and the closed-form
volume head, writes ``<out>/report.json`` and logs a table. A dataset without
news (ruwar) runs the ``none`` arm only.

Example (r/ukpolitics 2022, daily windows, the COLING news, on GPU 1):

    uv run python scripts/evaluate_belief_wm_v4.py --dataset ukpolitics --feed coling \\
        --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v4/ukpolitics

ruwar, 6-hour windows from 2022-01-01 with its own recipe:

    uv run python scripts/evaluate_belief_wm_v4.py --dataset ruwar --window 6h \\
        --since 2022-01-01 --belief-dim 24 --prediction-slices 384 --arms none \\
        --device cuda:1 --out outputs/evaluation_v4/ruwar
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from beliefwm.data.catalog import DatasetSpec, get_dataset, utc_date
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.evaluation.folds import DEFAULT_FOLDS
from beliefwm.evaluation.participation import (
    ARMS,
    CountScore,
    NewsArm,
    NewsGate,
    PairedNewsGate,
    count_score_dict,
    count_table,
    news_arms,
    persistence_counts,
    reweighted_model_counts,
    score_counts,
    volume_head_model,
)
from beliefwm.evaluation.report import round_significant
from beliefwm.evaluation.world_model import TrainedModels
from beliefwm.model.config import BeliefWMv4Config
from beliefwm.module.encoder import EncoderConfig
from beliefwm.news.actions import WINDOW_NEWS
from beliefwm.news.load import load_news
from beliefwm.population.load import load_post_stances, load_series
from beliefwm.population.series import PopulationSeries
from beliefwm.train.config import TrainConfig
from beliefwm.train.windows import DEFAULT_MIN_USERS, WindowIndex

logger = logging.getLogger("evaluate_belief_wm_v4")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line options; unset model and training options keep the defaults."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, help="Dataset name from the catalog.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory.")
    parser.add_argument("--feed", default=None, help="News feed (default: the dataset's first).")
    parser.add_argument("--window", default="1d", help="Window width (default: 1d).")
    parser.add_argument("--min-users", type=int, default=DEFAULT_MIN_USERS)
    parser.add_argument("--since", type=utc_date, default=None, metavar="YYYY-MM-DD")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument(
        "--placebo-shift", type=int, default=None, help="Windows (default: half the series)."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--belief-dim", type=int, default=None)
    parser.add_argument("--prediction-slices", type=int, default=None)
    parser.add_argument("--prototypes", type=int, default=None, help="Number of prototypes.")
    parser.add_argument(
        "--cells-per-user",
        type=float,
        default=None,
        help="How many prototypes a user goes to on average; it sets the temperature.",
    )
    parser.add_argument(
        "--interactions",
        action="store_true",
        help="Let the calendar and the news move each prototype by its position.",
    )
    parser.add_argument(
        "--user-consistency",
        type=float,
        default=None,
        help="Weight of the user-consistency loss (0 leaves it out).",
    )
    parser.add_argument(
        "--stance-weight",
        type=float,
        default=None,
        help="Weight of the stance-readout loss, a diagnostic (0 leaves it out).",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def configs(args: argparse.Namespace) -> tuple[BeliefWMv4Config, TrainConfig]:
    """The model (without news) and the training settings the options ask for."""
    model = BeliefWMv4Config()
    if args.belief_dim is not None:
        model = replace(model, encoder=EncoderConfig(belief_dim=args.belief_dim))
    if args.prediction_slices is not None:
        model = replace(model, prediction_slices=args.prediction_slices)
    predictor = model.predictor
    if args.prototypes is not None:
        predictor = replace(predictor, count=args.prototypes)
    if args.cells_per_user is not None:
        predictor = replace(predictor, cells_per_user=args.cells_per_user)
    if args.interactions:
        predictor = replace(predictor, interactions=True)
    if args.user_consistency is not None:
        model = replace(
            model, weights=replace(model.weights, user_consistency=args.user_consistency)
        )
    if args.stance_weight is not None:
        model = replace(model, weights=replace(model.weights, stance=args.stance_weight))
    model = replace(model, predictor=predictor)
    train_config = TrainConfig(device=args.device, stride_mix=(1,))
    if args.epochs is not None:
        train_config = replace(train_config, epochs=args.epochs)
    return model, train_config


def arms_of(
    spec: DatasetSpec, args: argparse.Namespace, series: PopulationSeries
) -> tuple[str | None, int, list[NewsArm]]:
    """The feed, the placebo shift and the arms; ``none`` alone for a dataset without news.

    Raises:
        ValueError: If a news arm is asked of a dataset without news.
    """
    shift = args.placebo_shift if args.placebo_shift is not None else series.length // 2
    if not spec.news_feeds:
        if tuple(args.arms) != ("none",):
            raise ValueError(f"{spec.name} has no news feed: run --arms none")
        return None, shift, [NewsArm("none", None)]
    feed = args.feed or spec.news_feeds[0].name
    return feed, shift, news_arms(load_news(spec, feed, series), tuple(args.arms), shift)


def _gate(series: PopulationSeries, arm: NewsArm) -> PairedNewsGate | None:
    if arm.actions is None or arm.paired is None:
        return None
    return PairedNewsGate(NewsGate(series, arm.actions), arm.paired)


def main(argv: list[str] | None = None) -> int:
    """Evaluate and write the report; returns the process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    spec = get_dataset(args.dataset)
    series = load_series(spec, args.window, min_users=args.min_users, since=args.since)
    stances = load_post_stances(spec, since=args.since)
    index = WindowIndex.from_store(
        # Read into RAM: training revisits every window each epoch, and a busy
        # machine evicts a memory map from the page cache between visits.
        EmbeddingStore.load(spec.embeddings_dir(), mmap=False),
        args.window,
        min_users=args.min_users,
        since=args.since,
        post_stances=stances if args.stance_weight else None,
    )
    try:
        feed, shift, arms = arms_of(spec, args, series)
    except ValueError as error:
        logger.error("%s", error)
        return 1
    base, train_config = configs(args)
    scoring = {"folds": args.folds}
    logger.info("%s, feed %s: %s", spec.name, feed, json.dumps(series.summary()))

    persistence = persistence_counts(series, **scoring)
    controls = [
        score_counts("volume-head", arm.name, volume_head_model(series, arm), series, **scoring)
        for arm in arms
    ]
    seeds: dict[str, list[CountScore]] = {}
    for seed in args.seeds:
        scores: list[CountScore] = []
        for arm in arms:
            width = 0 if arm.actions is None else len(WINDOW_NEWS)
            source = TrainedModels(
                index,
                replace(base, predictor=replace(base.predictor, news_dim=width)),
                replace(train_config, seed=seed),
                args.out / "checkpoints" / arm.name / f"seed{seed}",
                actions=_gate(series, arm),
            )
            model = reweighted_model_counts(source, index, series, stances)
            scores.append(score_counts("belief-wm-v4", arm.name, model, series, **scoring))
        seeds[str(seed)] = scores
        logger.info("seed %d\n%s", seed, count_table(persistence, [*controls, *scores]))

    report: dict[str, Any] = {
        "dataset": spec.name,
        "feed": feed,
        "window": args.window,
        "since": None if args.since is None else args.since.date().isoformat(),
        "placebo_shift": shift,
        "series": series.summary(),
        "scoring": scoring,
        "model": asdict(base),
        "train": asdict(train_config),
        "persistence_log_count_mse": round_significant(persistence, 5),
        "controls": [count_score_dict(score) for score in controls],
        "seeds": {
            seed: [count_score_dict(score) for score in scores] for seed, scores in seeds.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %s", args.out / "report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
