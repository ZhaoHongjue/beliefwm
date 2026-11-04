"""Score BeliefWMv2 and the news on one dataset: who shows up, by class.

For every news arm (``none``, ``reaction``, ``placebo``) and seed, every fold
trains a new BeliefWMv2 (cached under ``<out>/checkpoints/<arm>/seed<k>``); the
gate decides on each fold's training steps whether the news may act. Scores the
held-out ``log(1 + n_c)`` of every class against persistence and the closed-form
volume head, writes ``<out>/report.json`` and logs a table.

Example (r/ukpolitics 2022, daily windows, the COLING news, on GPU 1):

    uv run python scripts/evaluate_belief_wm_v2.py --dataset ukpolitics --feed coling \\
        --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v2/ukpolitics
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from beliefwm.data.catalog import get_dataset, utc_date
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.evaluation.folds import DEFAULT_FOLDS
from beliefwm.evaluation.participation import (
    ARMS,
    CountScore,
    NewsGate,
    news_arms,
    persistence_counts,
    score_counts,
    volume_head_model,
    world_model_counts,
)
from beliefwm.evaluation.report import round_significant
from beliefwm.evaluation.world_model import TrainedModels, WorldModelRuns
from beliefwm.model.config import BeliefWMv1Config, BeliefWMv2Config
from beliefwm.module.encoder import EncoderConfig
from beliefwm.news.actions import ACTION_FEATURES
from beliefwm.news.load import load_news
from beliefwm.population.load import load_post_stances, load_series
from beliefwm.train.config import TrainConfig
from beliefwm.train.windows import DEFAULT_MIN_USERS, WindowIndex

logger = logging.getLogger("evaluate_belief_wm_v2")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Command-line options; unset model and training options keep the recipe defaults."""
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
    parser.add_argument("--mass-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--stride-mix", type=int, nargs="+", default=[1], help="Strides (default: 1)."
    )
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def configs(args: argparse.Namespace) -> tuple[BeliefWMv1Config, TrainConfig]:
    """The BeliefWMv1 part and the training settings the options ask for."""
    base = BeliefWMv1Config()
    if args.belief_dim is not None:
        base = replace(base, encoder=EncoderConfig(belief_dim=args.belief_dim))
    if args.prediction_slices is not None:
        base = replace(base, prediction_slices=args.prediction_slices)
    train_config = TrainConfig(device=args.device, stride_mix=tuple(args.stride_mix))
    if args.epochs is not None:
        train_config = replace(train_config, epochs=args.epochs)
    return base, train_config


def score_dict(score: CountScore) -> dict[str, Any]:
    """One score as JSON."""
    return {
        "model": score.name,
        "arm": score.arm,
        "log_count_mse": round_significant(score.log_count_mse, 5),
        "volume_mse": round_significant(score.volume_mse, 5),
        "share_mse": round_significant(score.share_mse, 5),
        "folds": [
            {
                "train_steps": fold.train_steps,
                "log_count_mse": round_significant(fold.log_count_mse, 5),
                "news_open": fold.news_open,
            }
            for fold in score.folds
        ],
    }


def table(persistence: float, scores: list[CountScore]) -> str:
    """The scores as aligned text."""
    lines = [f"{'model':<16}{'arm':<10}{'log-count MSE':>15}{'volume MSE':>12}{'gate':>12}"]
    lines.append(f"{'persistence':<16}{'':<10}{persistence:>15.5f}")
    for score in scores:
        gates = "".join(
            "-" if fold.news_open is None else "+" if fold.news_open else "0"
            for fold in score.folds
        )
        lines.append(
            f"{score.name:<16}{score.arm:<10}{score.log_count_mse:>15.5f}"
            f"{score.volume_mse:>12.5f}{gates:>12}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Evaluate and write the report; returns the process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    spec = get_dataset(args.dataset)
    if not spec.news_feeds:
        logger.error("%s has no news feed", spec.name)
        return 1
    feed = args.feed or spec.news_feeds[0].name
    series = load_series(spec, args.window, min_users=args.min_users, since=args.since)
    index = WindowIndex.from_store(
        EmbeddingStore.load(spec.embeddings_dir()),
        args.window,
        min_users=args.min_users,
        since=args.since,
    )
    stances = load_post_stances(spec, since=args.since)
    shift = args.placebo_shift if args.placebo_shift is not None else series.length // 2
    arms = news_arms(load_news(spec, feed, series), tuple(args.arms), shift)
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
            model_config = BeliefWMv2Config(
                base=base,
                mass_weight=args.mass_weight,
                action_dim=0 if arm.actions is None else len(ACTION_FEATURES),
            )
            source = TrainedModels(
                index,
                model_config,
                replace(train_config, seed=seed),
                args.out / "checkpoints" / arm.name / f"seed{seed}",
                actions=None if arm.actions is None else NewsGate(series, arm.actions),
            )
            runs = WorldModelRuns(source, index, series, stances)
            model = world_model_counts(runs, source, seed)
            scores.append(score_counts("belief-wm-v2", arm.name, model, series, **scoring))
        seeds[str(seed)] = scores
        logger.info("seed %d\n%s", seed, table(persistence, [*controls, *scores]))

    report: dict[str, Any] = {
        "dataset": spec.name,
        "feed": feed,
        "window": args.window,
        "since": None if args.since is None else args.since.date().isoformat(),
        "placebo_shift": shift,
        "series": series.summary(),
        "scoring": scoring,
        "model": asdict(BeliefWMv2Config(base=base, mass_weight=args.mass_weight)),
        "train": asdict(train_config),
        "persistence_log_count_mse": round_significant(persistence, 5),
        "controls": [score_dict(score) for score in controls],
        "seeds": {seed: [score_dict(score) for score in scores] for seed, scores in seeds.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %s", args.out / "report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
