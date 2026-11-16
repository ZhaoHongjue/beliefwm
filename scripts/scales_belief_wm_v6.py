"""At which time scale could the LLM stance histogram be forecast, and does the composition help?

Days are joined into blocks of 1 to 14 days; the second half of the corpus is
the test period. Two questions per block length:

1. Without any model (events): how far is the better of persistence and the
   training histogram from the floor, the error left when the next block's
   tweets are redrawn (every tweet with all who posted or retweeted it)?
2. With the fold-0 models (slots, files of ``run_belief_wm_v6.py --dump``):
   does a stance state per prototype, mixed by the composition of the block
   before or by the one that came (a bound), beat one state for the whole crowd?

    scripts/run_belief_wm_v6_folds.sh h8_main "0" --dump outputs/v6/days
    uv run python scripts/scales_belief_wm_v6.py --dataset uk_liz_truss outputs/v6/days/h8_main
"""

from __future__ import annotations

import argparse
import glob
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from beliefwm.v6.data import PERIODS, load_corpus
from beliefwm.v6.stance import BINS, DECAYS, PSEUDO_COUNTS, filtered, stance_bins, wasserstein

Array = NDArray[np.float64]
SPANS = (1, 2, 3, 7, 14)
DRAWS = 200


def shares(counts: Array, axis: int = -1) -> Array:
    """Counts as shares along an axis."""
    return counts / np.clip(counts.sum(axis=axis, keepdims=True), 1e-12, None)


def floors(dataset: str, skip_days: int) -> None:
    """Persistence, training histogram and resampling floor of every block length."""
    start, total = PERIODS[dataset]
    start, total = start + 86400.0 * skip_days, total - skip_days
    corpus = load_corpus(
        Path("outputs/reactions") / dataset,
        start=start,
        center_before_day=total // 2,
        hours=3,
        device="cpu",
    )
    days = corpus.num_windows // corpus.per_day
    score = corpus.stance[corpus.event_item]
    known = np.flatnonzero(~np.isnan(score))
    day = corpus.slot_window[corpus.event_slot[known]] // corpus.per_day
    item, bins = corpus.event_item[known], stance_bins(score[known])
    half = round(total / 2)
    rng = np.random.default_rng(0)
    usual = shares(np.bincount(bins[day < half], minlength=BINS)[None].astype(np.float64))
    print("| block | blocks | persistence | training histogram | floor | room | effective tweets |")
    print("|---|---|---|---|---|---|---|")
    for span in SPANS:
        first = np.arange(half, days - span + 1, span)
        block = np.full(days, -1)
        for index, begin in enumerate(first):
            block[begin : begin + span] = index
        of_event = block[day]
        inside = of_event >= 0
        histogram = np.zeros((len(first), BINS))
        np.add.at(histogram, (of_event[inside], bins[inside]), 1.0)
        histogram = shares(histogram)
        before = (day >= half - span) & (day < half)
        earlier = shares(np.bincount(bins[before], minlength=BINS)[None].astype(np.float64))
        previous = np.concatenate([earlier, histogram[:-1]])
        floor, effective = np.zeros(len(first)), np.zeros(len(first))
        for index in range(len(first)):
            rows = np.flatnonzero(of_event == index)
            ids, inverse, size = np.unique(item[rows], return_inverse=True, return_counts=True)
            table = np.zeros((ids.size, BINS))
            np.add.at(table, (inverse, bins[rows]), 1.0)
            drawn = rng.multinomial(ids.size, np.full(ids.size, 1 / ids.size), size=DRAWS)
            floor[index] = wasserstein(shares(drawn @ table), histogram[index][None]).mean()
            effective[index] = 1 / ((size / size.sum()) ** 2).sum()
        last = float(wasserstein(histogram, previous).mean())
        mean = float(wasserstein(histogram, usual).mean())
        room = 100 * (1 - floor.mean() / min(last, mean))
        print(
            f"| {span} days | {len(first)} | {last:.4f} | {mean:.4f} | {floor.mean():.4f} "
            f"| {room:.0f}% | {np.median(effective):.0f} |"
        )


def composition_help(prefix: str) -> None:
    """Per block length: one stance state for the crowd against one per prototype."""
    print("\n| block | persistence | population filter | prototypes x this block ", end="")
    print("| prototypes x next block (bound) | bound against the population filter |")
    print("|---|---|---|---|---|---|")
    for span in SPANS:
        rows: dict[str, list[float]] = {}
        for path in sorted(glob.glob(f"{prefix}_f0_s*.npz")):
            data = np.load(path)
            classes = data["stance_classes"]
            cut = int(data["test"].min()) + 1
            count = classes.shape[0] // span
            offset = classes.shape[0] - count * span
            blocks = classes[offset:].reshape(count, span, BINS, -1).sum(axis=1)
            begin = offset + np.arange(count) * span
            train = np.flatnonzero(begin + span <= cut)[:-1]
            test = np.flatnonzero(begin >= cut) - 1
            test = test[test >= 0]
            if len(train) < 4 or len(test) < 2:
                continue
            goal, share = shares(blocks.sum(axis=2)), shares(blocks.sum(axis=1))
            seen = blocks[: train.max() + 2]
            everyone = shares(seen.sum(axis=(0, 2)))[:, None]
            usual = shares(seen.sum(axis=0), axis=0)

            def chosen(
                make: Callable[[float, float], Array], goal: Array = goal, train: Array = train
            ) -> Array:
                """The forecasts of the decay and pseudo-count best on the training blocks."""
                best: tuple[float, Array] | None = None
                for decay in DECAYS:
                    for pseudo in PSEUDO_COUNTS:
                        forecast = make(decay, pseudo)
                        error = float(wasserstein(goal[train + 1], forecast[train]).mean())
                        if best is None or error < best[0]:
                            best = (error, forecast)
                assert best is not None
                return best[1]

            def crowd(
                decay: float, pseudo: float, blocks: Array = blocks, everyone: Array = everyone
            ) -> Array:
                state = filtered(blocks.sum(axis=2, keepdims=True), everyone, decay, pseudo)
                return (everyone + decay * (state - everyone))[:-1, :, 0]

            def split(
                mix: Array, blocks: Array = blocks, usual: Array = usual
            ) -> Callable[[float, float], Array]:
                def make(decay: float, pseudo: float) -> Array:
                    state = filtered(blocks, usual, decay, pseudo)
                    ahead = usual + decay * (state - usual)
                    return np.einsum("tbk,tk->tb", ahead[:-1], mix)

                return make

            made = {
                "persistence": goal[:-1],
                "population": chosen(crowd),
                "this": chosen(split(share[:-1])),
                "next": chosen(split(share[1:])),
            }
            for name, forecast in made.items():
                rows.setdefault(name, []).append(
                    float(wasserstein(goal[test + 1], forecast[test]).mean())
                )
        if not rows:
            continue
        mean = {name: float(np.mean(values)) for name, values in rows.items()}
        gain = 100 * (1 - mean["next"] / mean["population"])
        print(
            f"| {span} days | {mean['persistence']:.4f} | {mean['population']:.4f} "
            f"| {mean['this']:.4f} | {mean['next']:.4f} | {gain:+.0f}% |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prefixes", nargs="*", help="path prefix of the dumped runs (fold 0 is read)"
    )
    parser.add_argument("--dataset", choices=sorted(PERIODS), default="uk_liz_truss")
    parser.add_argument("--skip-days", type=int, default=0)
    args = parser.parse_args()
    print(f"{args.dataset}: the second half is the test period\n")
    floors(args.dataset, args.skip_days)
    for prefix in args.prefixes:
        print(f"\n{prefix}")
        composition_help(prefix)


if __name__ == "__main__":
    main()
