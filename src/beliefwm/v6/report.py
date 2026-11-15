"""What a trained BeliefWMv6 holds, made visible: prototypes, the belief map and the dynamics."""

from __future__ import annotations

import collections
import html
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import date2num
from numpy.typing import NDArray

from beliefwm.v6.data import Corpus
from beliefwm.v6.evaluate import Reading, forecast_days, forecast_z, kl_rows, read, states
from beliefwm.v6.model import BeliefWMv6

Array = NDArray[np.float64]

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
AGAINST, NEUTRAL, FOR = "#eb6834", "#d9d8d2", "#2a78d6"
STANCE_MAP = LinearSegmentedColormap.from_list("stance", [AGAINST, NEUTRAL, FOR])
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


@dataclass(frozen=True, slots=True)
class Landmarks:
    """What is known about a corpus from outside the model, to read a report against.

    Attributes:
        camps: Hashtags that name a camp. A user belongs to a camp when they
            used one of its tags.
        events: Dated events (``YYYY-MM-DD``, label) drawn on the time series.
    """

    camps: dict[str, tuple[str, ...]]
    events: tuple[tuple[str, str], ...]


LANDMARKS: dict[str, Landmarks] = {
    "uk_liz_truss": Landmarks(
        camps={
            "for Truss": ("lizforleader", "liz4leader", "intrusswetrust", "trussforpm", "liz4pm"),
            "for Sunak": ("ready4rishi", "readyforrishi", "rishi4pm"),
            "for Johnson": ("bringbackboris", "borisorbust", "backboris"),
            "Tories out": ("gtto", "toriesout", "generalelectionnow", "trussout", "torychaos"),
            "strikes / left": ("enoughisenough", "generalstrike", "dontpay"),
            "rejoin EU": ("rejoineu", "fbpe", "brexitreality", "torybrexitdisaster"),
            "Scottish independence": ("indyref2", "scottishindependence", "yesscot", "youyesyet"),
        },
        events=(
            ("2022-07-07", "Johnson resigns"),
            ("2022-09-05", "Truss wins"),
            ("2022-09-08", "Queen dies"),
            ("2022-09-23", "mini-budget"),
            ("2022-10-14", "Kwarteng sacked"),
            ("2022-10-20", "Truss resigns"),
        ),
    ),
    "russophobia": Landmarks(
        camps={
            "with Ukraine": (
                "standwithukraine",
                "armukrainenow",
                "slavaukraini",
                "stoprussia",
                "nafo",
                "nafofellas",
            ),
            "Russia as a terrorist state": (
                "russiaisaterroriststate",
                "russianwarcrimes",
                "genocideofukrainians",
                "ruscism",
                "putinwarcriminal",
            ),
            "visa ban for Russians": ("visaban", "visabanforrussians"),
            "Ukrainian place names": ("kyiv", "kharkiv", "luhansk", "mykolaiv", "donbas"),
            "Russian place names": ("kiev", "kharkov", "lugansk", "nikolaev", "donbass"),
            "denazification": (
                "denazification",
                "denazifyukraine",
                "naziukraine",
                "ukrainianneonazis",
                "zelenskywarcriminal",
            ),
            "The Duran": ("theduran", "alexchristoforou", "alexandermercouris"),
            "Ethiopia / Eritrea": ("ethiopia", "eritrea", "tigray", "nomore", "tplf"),
        },
        events=(
            ("2022-05-09", "Victory Day"),
            ("2022-05-20", "Azovstal falls"),
            ("2022-08-11", "visa-ban debate"),
            ("2022-09-21", "mobilisation"),
            ("2022-09-30", "annexations"),
            ("2022-11-11", "Kherson retaken"),
        ),
    ),
}
_TAG = re.compile(r"#(\w+)")


@dataclass(frozen=True, slots=True)
class Portrait:
    """Everything the report shows, computed once.

    Attributes:
        order: Prototypes sorted from most against to most for.
        stance: ``(K,)`` mean LLM stance of the users of each prototype.
        share: ``(K,)`` mean share of each prototype in a window's crowd.
        users: Users with enough retweets to be placed.
        user_belief: ``(U, D)`` their unit mean beliefs.
        user_stance: ``(U,)`` their mean LLM stance (NaN when unscored).
        user_prototype: ``(U,)`` their prototype.
        camps: Names of the hashtag camps.
        camp_lift: ``(camps, K)`` how much more of a camp sits on a prototype than of all users.
        camp_size: Users of each camp.
        tweets: The most telling tweets of each prototype.
        tags: The most telling hashtags of each prototype, with their lift.
    """

    order: NDArray[np.int64]
    stance: Array
    share: Array
    users: NDArray[np.int64]
    user_belief: Array
    user_stance: Array
    user_prototype: NDArray[np.int64]
    camps: tuple[str, ...]
    camp_lift: Array
    camp_size: NDArray[np.int64]
    tweets: list[list[str]]
    tags: list[list[tuple[str, float]]]


def portrait(
    model: BeliefWMv6,
    corpus: Corpus,
    reading: Reading,
    camps: dict[str, tuple[str, ...]],
    *,
    min_retweets: int = 16,
) -> Portrait:
    """Place users, read the prototypes' stances, camps, tweets and hashtags."""
    count = model.config.prototypes
    item_tags: dict[int, frozenset[str]] = {}
    camp_tags = {tag: index for index, tags in enumerate(camps.values()) for tag in tags}
    retweets = np.bincount(corpus.retweet_user, minlength=corpus.num_users)
    users = np.flatnonzero(retweets >= min_retweets)
    slot_of = np.full(corpus.num_users, -1)
    slot_of[users] = np.arange(users.size)

    def tags_of(item: int) -> frozenset[str]:
        if item not in item_tags:
            item_tags[item] = frozenset(tag.lower() for tag in _TAG.findall(corpus.texts[item]))
        return item_tags[item]

    # A user's place comes from retweets without any camp hashtag,
    # so a camp is never read off its own tag.
    clean = np.array(
        [not (tags_of(int(item)) & camp_tags.keys()) for item in corpus.retweet_item],
        dtype=np.bool_,
    )
    placed = (slot_of[corpus.retweet_user] >= 0) & clean
    total = torch.zeros(
        users.size, reading.item_beliefs.shape[1], device=reading.item_beliefs.device
    )
    total.index_add_(
        0,
        torch.from_numpy(slot_of[corpus.retweet_user[placed]]).to(total.device),
        reading.item_beliefs[torch.from_numpy(corpus.retweet_item[placed]).to(total.device)],
    )
    with torch.no_grad():
        user_prototype = model.scores(total).argmax(1).cpu().numpy()
    belief = torch.nn.functional.normalize(total, dim=1).double().cpu().numpy()

    scores = corpus.stance[corpus.event_item]
    event_user = corpus.slot_user[corpus.event_slot]
    scored = ~np.isnan(scores)
    sums = np.bincount(event_user[scored], weights=scores[scored], minlength=corpus.num_users)
    seen = np.bincount(event_user[scored], minlength=corpus.num_users)
    with np.errstate(invalid="ignore"):
        user_stance = np.where(seen[users] >= 3, sums[users] / np.maximum(seen[users], 1), np.nan)
    stance = np.array(
        [
            np.nanmean(user_stance[user_prototype == k]) if (user_prototype == k).any() else 0.0
            for k in range(count)
        ]
    )
    order = np.argsort(stance)

    # camps
    in_camp = np.zeros((len(camps), users.size), dtype=np.bool_)
    user_tags: list[set[str]] = [set() for _ in range(users.size)]
    for user, item in zip(event_user, corpus.event_item, strict=True):
        slot = slot_of[user]
        if slot >= 0:
            tags = tags_of(int(item))
            user_tags[slot] |= tags
            for tag in tags & camp_tags.keys():
                in_camp[camp_tags[tag], slot] = True
    base = np.bincount(user_prototype, minlength=count) / users.size
    lift = np.stack(
        [
            np.bincount(user_prototype[members], minlength=count)
            / max(int(members.sum()), 1)
            / base
            for members in in_camp
        ]
    )

    # telling hashtags: used by many more of a prototype's users than of all users
    tag_users: collections.Counter[str] = collections.Counter()
    per: list[collections.Counter[str]] = [collections.Counter() for _ in range(count)]
    for slot, used in enumerate(user_tags):
        tag_users.update(used)
        per[user_prototype[slot]].update(used)
    sizes = np.bincount(user_prototype, minlength=count)
    telling = []
    for k in range(count):
        rows = [
            (tag, (n / max(sizes[k], 1)) / (tag_users[tag] / users.size))
            for tag, n in per[k].items()
            if tag_users[tag] >= 60 and n >= 15
        ]
        telling.append(sorted(rows, key=lambda row: -row[1])[:8])

    # telling tweets: widely endorsed items the prototype claims most
    endorsed = np.bincount(corpus.event_item, minlength=len(corpus.texts))
    popular = np.flatnonzero(endorsed >= 25)
    with torch.no_grad():
        claim = (
            torch.softmax(
                model.scores(reading.item_beliefs[torch.from_numpy(popular).to(total.device)]),
                dim=1,
            )
            .cpu()
            .numpy()
        )
    tweets = [
        [corpus.texts[int(popular[i])] for i in np.argsort(-claim[:, k])[:5]] for k in range(count)
    ]
    return Portrait(
        order=order,
        stance=stance,
        share=reading.composition.mean(0),
        users=users,
        user_belief=belief,
        user_stance=user_stance,
        user_prototype=user_prototype,
        camps=tuple(camps),
        camp_lift=lift,
        camp_size=in_camp.sum(1),
        tweets=tweets,
        tags=telling,
    )


def _style(axis: Axes) -> None:
    axis.set_facecolor(SURFACE)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def _name(rank: int) -> str:
    return f"P{rank + 1}"


def figure_map(model: BeliefWMv6, picture: Portrait, path: Path) -> None:
    """Users on the two axes that best tell the prototypes apart, by stance and by prototype."""
    count = len(picture.order)
    centre = picture.user_belief.mean(0)
    sizes = np.bincount(picture.user_prototype, minlength=count)
    centroids = np.stack(
        [
            picture.user_belief[picture.user_prototype == k].mean(0) if sizes[k] else centre
            for k in range(count)
        ]
    )
    _, _, basis = np.linalg.svd((centroids - centre) * np.sqrt(sizes)[:, None], full_matrices=False)
    xy = (picture.user_belief - centre) @ basis[:2].T
    pxy = (centroids - centre) @ basis[:2].T
    rank_of = np.empty(count, dtype=np.int64)
    rank_of[picture.order] = np.arange(count)
    figure, axes = plt.subplots(
        1, 2, figsize=(12.4, 5.2), facecolor=SURFACE, sharex=True, sharey=True
    )
    for axis in axes:
        _style(axis)
        axis.set_xlabel("first axis between prototypes", color=MUTED, fontsize=9)
    axes[0].set_ylabel("second axis between prototypes", color=MUTED, fontsize=9)
    known = ~np.isnan(picture.user_stance)
    axes[0].scatter(xy[~known, 0], xy[~known, 1], s=3, color=GRID, linewidths=0)
    dots = axes[0].scatter(
        xy[known, 0],
        xy[known, 1],
        s=4,
        c=picture.user_stance[known],
        cmap=STANCE_MAP,
        vmin=-0.6,
        vmax=0.6,
        linewidths=0,
        alpha=0.7,
    )
    bar = figure.colorbar(dots, ax=axes[0], fraction=0.035, pad=0.02)
    bar.set_label(
        "user's mean LLM stance (against - for); never seen in training", color=MUTED, fontsize=8
    )
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    bar.outline.set_visible(False)
    axes[0].set_title("Users in belief space, by LLM stance", color=INK, fontsize=11, loc="left")
    colors = np.array(SERIES)[rank_of[picture.user_prototype] % len(SERIES)]
    axes[1].scatter(xy[:, 0], xy[:, 1], s=4, c=colors, linewidths=0, alpha=0.6)
    for rank, k in enumerate(picture.order):
        if not sizes[k]:
            continue
        axes[1].text(
            pxy[k, 0],
            pxy[k, 1],
            _name(rank),
            fontsize=10,
            color=INK,
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": SURFACE,
                "edgecolor": SERIES[rank % len(SERIES)],
                "linewidth": 1.6,
            },
        )
    axes[1].set_title(
        "The same users, by prototype (labels at each prototype's users' centre)",
        color=INK,
        fontsize=11,
        loc="left",
    )
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)


def figure_prototypes(picture: Portrait, path: Path) -> None:
    """Each prototype's stance and size."""
    count = len(picture.order)
    figure, axes = plt.subplots(
        1, 2, figsize=(8.4, 0.42 * count + 1.2), facecolor=SURFACE, sharey=True
    )
    names = [_name(rank) for rank in range(count)]
    stance = picture.stance[picture.order]
    for axis in axes:
        _style(axis)
        axis.grid(axis="y", visible=False)
    axes[0].barh(
        names, stance, color=[STANCE_MAP((value + 0.6) / 1.2) for value in stance], height=0.6
    )
    axes[0].axvline(0, color=MUTED, linewidth=0.8)
    axes[0].set_title("mean stance of the prototype's users", color=INK, fontsize=10, loc="left")
    axes[1].barh(names, picture.share[picture.order], color=MUTED, height=0.6)
    axes[1].set_title("mean share of a window's crowd", color=INK, fontsize=10, loc="left")
    axes[0].invert_yaxis()
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)


def figure_camps(picture: Portrait, path: Path) -> None:
    """Where each hashtag camp sits: its share of every prototype over all users' share."""
    lift = picture.camp_lift[:, picture.order]
    figure, axis = plt.subplots(figsize=(8.4, 0.5 * len(picture.camps) + 1.3), facecolor=SURFACE)
    cmap = LinearSegmentedColormap.from_list("lift", [SURFACE, "#86b6ef", "#0d366b"])
    image = axis.imshow(np.log2(np.clip(lift, 0.25, 8)), cmap=cmap, vmin=-1, vmax=3, aspect="auto")
    axis.set_xticks(
        range(lift.shape[1]),
        [_name(rank) for rank in range(lift.shape[1])],
        fontsize=9,
        color=MUTED,
    )
    axis.set_yticks(
        range(len(picture.camps)),
        [
            f"{name}  (n={size})"
            for name, size in zip(picture.camps, picture.camp_size, strict=True)
        ],
        fontsize=9,
        color=INK,
    )
    for row in range(lift.shape[0]):
        for column in range(lift.shape[1]):
            value = lift[row, column]
            axis.text(
                column,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="#ffffff" if value > 2.5 else INK,
            )
    for side in axis.spines.values():
        side.set_visible(False)
    axis.tick_params(length=0)
    axis.set_title(
        "Hashtag camps on the prototypes: times more than expected (1.0 = no preference)",
        color=INK,
        fontsize=10,
        loc="left",
    )
    del image
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)


def daily(corpus: Corpus, composition: Array) -> tuple[Array, Array]:
    """Daily compositions and users from window ones."""
    per_day = corpus.per_day
    users = corpus.window_users().astype(np.float64).reshape(-1, per_day)
    comp = composition.reshape(users.shape[0], per_day, -1)
    total = users.sum(1)
    return (comp * users[:, :, None]).sum(1) / np.maximum(total, 1)[:, None], total


def figure_series(
    corpus: Corpus,
    picture: Portrait,
    composition: Array,
    cut_day: int,
    events: tuple[tuple[str, str], ...],
    path: Path,
) -> None:
    """The daily composition over time, prototypes stacked from against to for."""
    day_comp, day_users = daily(corpus, composition)
    days = np.arange(day_comp.shape[0])
    shown = day_users >= 200
    start = datetime.fromtimestamp(corpus.start, tz=UTC)
    dates = np.array([start + timedelta(days=int(d)) for d in days])
    figure, axes = plt.subplots(
        2, 1, figsize=(9.6, 5.6), facecolor=SURFACE, sharex=True, height_ratios=[3, 1]
    )
    for axis in axes:
        _style(axis)
    ordered = day_comp[:, picture.order]
    smooth = np.where(shown[:, None], ordered, np.nan)
    count = ordered.shape[1]
    colors = [STANCE_MAP((picture.stance[k] + 0.6) / 1.2) for k in picture.order]
    lower = np.zeros(len(days))
    for rank in range(count):
        upper = lower + np.nan_to_num(smooth[:, rank])
        axes[0].fill_between(
            dates, lower, upper, where=shown, color=colors[rank], linewidth=0.6, edgecolor=SURFACE
        )
        middle = (lower[shown][-1] + upper[shown][-1]) / 2
        axes[0].text(
            dates[shown][-1] + timedelta(days=1),
            middle,
            _name(rank),
            fontsize=8,
            color=MUTED,
            va="center",
        )
        lower = upper
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("share of the day's crowd", color=MUTED, fontsize=9)
    axes[0].set_title(
        "Daily composition, prototypes stacked from most against (bottom) to most for (top)",
        color=INK,
        fontsize=10,
        loc="left",
        pad=46,
    )
    axes[1].fill_between(dates, 0, day_users, color=MUTED, linewidth=0)
    axes[1].set_ylabel("active users", color=MUTED, fontsize=9)
    for date, label in events:
        moment = datetime.fromisoformat(date).replace(tzinfo=UTC)
        for axis in axes:
            axis.axvline(moment, color=INK, linewidth=0.7, linestyle=(0, (2, 2)))
        axes[0].text(
            moment, 1.01, label, fontsize=7.5, color=INK, rotation=30, ha="left", va="bottom"
        )
    cut = start + timedelta(days=cut_day)
    axes[1].axvline(cut, color=FOR, linewidth=1.2)
    axes[1].text(cut, day_users.max() * 0.9, " training ends", fontsize=8, color=FOR, va="top")
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)


def figure_forecast(
    model: BeliefWMv6,
    corpus: Corpus,
    picture: Portrait,
    composition: Array,
    cut_day: int,
    min_users: int,
    path: Path,
) -> None:
    """The crowd's lean on the days after the cut: observed, forecast a day ahead, yesterday's."""
    day_comp, day_users = daily(corpus, composition)
    users = corpus.window_users().astype(np.float64)
    cut = cut_day * corpus.per_day
    volume = users[:cut].reshape(-1, corpus.per_day).sum(0) / users[:cut].sum()
    predicted = forecast_days(model, composition, corpus.window_users(), min_users, volume)
    lean = day_comp @ picture.stance
    days = np.arange(cut_day, day_comp.shape[0] - 1)
    days = days[(day_users[days] >= 200) & (day_users[days + 1] >= 200)]
    start = datetime.fromtimestamp(corpus.start, tz=UTC)
    dates = np.array([start + timedelta(days=int(d) + 1) for d in days])
    figure, axis = plt.subplots(figsize=(9.6, 3.4), facecolor=SURFACE)
    _style(axis)
    axis.plot(dates, lean[days + 1], color=INK, linewidth=2, label="observed")
    axis.plot(
        dates,
        predicted[days] @ picture.stance,
        color=FOR,
        linewidth=2,
        label="model, forecast the evening before",
    )
    axis.plot(
        dates,
        lean[days],
        color=AGAINST,
        linewidth=1.4,
        linestyle=(0, (4, 2)),
        label="persistence (yesterday)",
    )
    axis.set_ylabel("lean of the crowd (stance of its prototypes)", color=MUTED, fontsize=9)
    axis.set_title(
        "Day-ahead forecast of the crowd's lean on the days after training",
        color=INK,
        fontsize=10,
        loc="left",
    )
    axis.legend(frameon=False, fontsize=8.5, labelcolor=MUTED, ncols=3, loc="lower left")
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)


def figure_surprise(
    model: BeliefWMv6,
    corpus: Corpus,
    composition: Array,
    cut_day: int,
    min_users: int,
    events: tuple[tuple[str, str], ...],
    path: Path,
) -> None:
    """How far each day fell from its forecast, in units of the uncertainty the model stated."""
    _, day_users = daily(corpus, composition)
    users = corpus.window_users()
    cut = cut_day * corpus.per_day
    volume = users[:cut].reshape(-1, corpus.per_day).sum(0) / users[:cut].sum()
    _, day_z = forecast_z(model, composition, users, min_users, volume)
    surprise = np.sqrt((day_z**2).mean(axis=1))
    days = np.arange(1, day_z.shape[0] + 1)
    shown = (day_users[days] >= 200) & (day_users[days - 1] >= 200)
    start = datetime.fromtimestamp(corpus.start, tz=UTC)
    dates = np.array([start + timedelta(days=int(d)) for d in days])
    # the clr coordinates of K shares have K - 1 free directions
    count = day_z.shape[1]
    draws = np.random.default_rng(0).chisquare(count - 1, 200_000) / count
    limit = float(np.sqrt(np.quantile(draws, 0.95)))
    above = shown & (surprise > limit)
    figure, axis = plt.subplots(figsize=(9.6, 3.6), facecolor=SURFACE)
    _style(axis)
    axis.bar(dates[shown & ~above], surprise[shown & ~above], width=0.8, color=NEUTRAL)
    axis.bar(dates[above], surprise[above], width=0.8, color=AGAINST)
    axis.axhline(limit, color=INK, linewidth=0.8, linestyle=(0, (4, 2)))
    axis.text(
        dates[-1],
        limit,
        "19 of 20 days should stay below this line ",
        fontsize=8,
        color=INK,
        va="bottom",
        ha="right",
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5},
    )
    top = float(surprise[shown].max()) * 1.05
    for date, label in events:
        moment = float(date2num(datetime.fromisoformat(date).replace(tzinfo=UTC)))  # type: ignore[no-untyped-call]
        axis.axvline(moment, color=INK, linewidth=0.7, linestyle=(0, (2, 2)))
        axis.text(moment, top, label, fontsize=7.5, color=INK, rotation=30, ha="left", va="bottom")
    cut_date = float(date2num(start + timedelta(days=cut_day)))  # type: ignore[no-untyped-call]
    axis.axvline(cut_date, color=FOR, linewidth=1.2)
    axis.text(cut_date, top * 0.92, " training ends", fontsize=8, color=FOR, va="top")
    axis.set_ylim(0, top)
    axis.set_ylabel("surprise (z-score, root mean square)", color=MUTED, fontsize=9)
    share = float(above.sum() / max(shown.sum(), 1))
    axis.set_title(
        f"Days the day-ahead forecast did not expect ({share:.0%} of days above the line)",
        color=INK,
        fontsize=10,
        loc="left",
        pad=46,
    )
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)


def horizon_scores(
    model: BeliefWMv6, corpus: Corpus, composition: Array, cut: int, min_users: int, longest: int
) -> dict[str, Array]:
    """Forecast error (KL, weighted by the target's users) by how many windows ahead, after ``cut``.

    The model against the two forecasts it sits between: the last window (best
    at once) and the training mean (best far ahead).
    """
    users = corpus.window_users()
    state = states(model, composition, users, min_users)
    trusted = users >= min_users
    log = np.log(np.clip(composition, 1e-9, None))
    clr = log - log.mean(1, keepdims=True)
    mean = np.average(clr[:cut][trusted[:cut]], axis=0, weights=users[:cut][trusted[:cut]])
    usual_share = np.exp(mean - mean.max())
    usual_share /= usual_share.sum()
    out: dict[str, list[float]] = {"model": [], "last window": [], "training mean": []}
    for horizon in range(1, longest + 1):
        source = np.arange(cut, composition.shape[0] - horizon)
        source = source[trusted[source] & trusted[source + horizon]]
        weight = users[source + horizon]
        goal = composition[source + horizon]
        with torch.no_grad():
            index = torch.from_numpy(source).to(state.device)
            ahead = model.predictor.ahead(state[index], horizon).exp()
        forecasts = {
            "model": ahead.double().cpu().numpy(),
            "last window": composition[source],
            "training mean": np.repeat(usual_share[None], source.size, 0),
        }
        for name, forecast in forecasts.items():
            out[name].append(float(np.average(kl_rows(goal, forecast), weights=weight)))
    return {name: np.array(values) for name, values in out.items()}


def figure_horizons(scores: dict[str, Array], hours: int, path: Path) -> None:
    """Forecast error by horizon: the model, the last window and the training mean."""
    figure, axis = plt.subplots(figsize=(7.6, 3.6), facecolor=SURFACE)
    _style(axis)
    ahead = np.arange(1, len(scores["model"]) + 1) * hours
    styles = {
        "model": (FOR, 2.2, "-"),
        "last window": (AGAINST, 1.8, (0, (4, 2))),
        "training mean": (MUTED, 1.8, (0, (1, 2))),
    }
    for name, (color, width, dash) in styles.items():
        axis.plot(ahead, scores[name], color=color, linewidth=width, linestyle=dash)
        side = {"model": "top", "training mean": "bottom"}.get(name, "center")
        axis.text(ahead[-1] + hours * 0.3, scores[name][-1], name, fontsize=9, color=MUTED, va=side)
    axis.set_xlim(0, ahead[-1] * 1.22)
    axis.set_ylim(0, None)
    axis.set_xlabel("hours ahead", color=MUTED, fontsize=9)
    axis.set_ylabel("forecast error (KL)", color=MUTED, fontsize=9)
    axis.set_title(
        "A deviation fades: forecast error by horizon on the days after training",
        color=INK,
        fontsize=10,
        loc="left",
    )
    figure.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)


_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;color:{ink};background:#f9f9f7;max-width:980px;
margin:2rem auto;padding:0 16px}}
img{{max-width:100%;background:{surface};border:1px solid {grid};border-radius:6px}}
h3 small,small{{color:{muted};font-weight:400}}
section{{background:{surface};border:1px solid {grid};border-radius:6px;padding:8px 16px;
margin:10px 0}}
.tags{{color:{muted}}}li{{margin:4px 0}}
</style>
<h1>{title}</h1><p>{notes}</p>
<p>The predictor keeps <b>{decay:.2f}</b> of a deviation per {hours}-hour window
(half-life {half_life:.0f} hours); {trust}</p>
<h2>Belief space</h2><img src="map.png" alt="users in belief space">
<h2>Prototypes</h2><img src="prototypes.png" alt="prototype stance and size">
<img src="camps.png" alt="hashtag camps on prototypes">
<h2>Dynamics</h2><img src="series.png" alt="daily composition">
<img src="forecast.png" alt="day-ahead forecast">
<img src="horizons.png" alt="forecast error by horizon">
{surprise}
<h2>What each prototype says</h2>
<p>Hashtags used by many more of the prototype's users than of all users (camp hashtags never
place a user), and the widely endorsed tweets the prototype claims most.</p>
{cards}</html>"""


def write_report(
    model: BeliefWMv6,
    corpus: Corpus,
    out: Path,
    *,
    cut_day: int,
    min_users: int,
    landmarks: Landmarks,
    title: str,
    notes: str = "",
) -> Portrait:
    """Write the figures and ``report.html`` of a trained model into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    reading = read(model, corpus)
    picture = portrait(model, corpus, reading, landmarks.camps)
    figure_map(model, picture, out / "map.png")
    figure_prototypes(picture, out / "prototypes.png")
    figure_camps(picture, out / "camps.png")
    figure_series(
        corpus, picture, reading.composition, cut_day, landmarks.events, out / "series.png"
    )
    figure_forecast(
        model, corpus, picture, reading.composition, cut_day, min_users, out / "forecast.png"
    )
    scores = horizon_scores(
        model, corpus, reading.composition, cut_day * corpus.per_day, min_users, 2 * corpus.per_day
    )
    figure_horizons(scores, corpus.hours, out / "horizons.png")
    predictor = model.predictor
    kalman = model.config.gain == "kalman"
    surprise = ""
    trust = (
        f"a window of <b>{float(predictor.pseudo_count.detach()):.0f}</b> users counts as much "
        "as the state carried so far."
    )
    if kalman:
        figure_surprise(
            model,
            corpus,
            reading.composition,
            cut_day,
            min_users,
            landmarks.events,
            out / "surprise.png",
        )
        surprise = '<img src="surprise.png" alt="days the forecast did not expect">'
        steady = float((predictor.process / (1 - predictor.decay**2)).detach())
        trust = (
            "a window is trusted by the Kalman gain: a window of "
            f"<b>{float(predictor.noise.detach()) / steady:.0f}</b> users is as certain as a "
            "state that has not been read for long."
        )
    half_life = np.log(0.5) / np.log(float(model.predictor.decay.detach())) * corpus.hours
    cards = []
    for rank, k in enumerate(picture.order):
        tags = " ".join(
            f"#{html.escape(tag)} <small>x{lift:.1f}</small>" for tag, lift in picture.tags[k]
        )
        tweets = "".join(f"<li>{html.escape(text[:280])}</li>" for text in picture.tweets[k][:4])
        placed = int((picture.user_prototype == k).sum())
        cards.append(
            f"<section><h3>{_name(rank)} <small>stance {picture.stance[k]:+.2f} · "
            f"{picture.share[k]:.0%} of a crowd · {placed} placed users</small></h3>"
            f"<p class='tags'>{tags or '-'}</p><ul>{tweets}</ul></section>"
        )
    page = _PAGE.format(
        title=html.escape(title),
        notes=notes,
        ink=INK,
        surface=SURFACE,
        grid=GRID,
        muted=MUTED,
        decay=float(model.predictor.decay.detach()),
        hours=corpus.hours,
        half_life=half_life,
        trust=trust,
        surprise=surprise,
        cards="".join(cards),
    )
    (out / "report.html").write_text(page)
    return picture
