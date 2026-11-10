"""One action per transition: the news that arrives between two observations.

Row ``t`` acts on the transition ``t -> t + 1`` and describes the **target**
window's news: its attention mass, the surge of that mass over the source
window, and its reaction pressure. It is a what-if reading -- "given this news
tomorrow, how many people post tomorrow?" -- not a forecast from today's news.

The **placebo** misaligns the actions circularly: row ``t`` takes the real row
``t - shift``. Same values, same distribution, wrong days.

BeliefWMv3 reads the news of both windows instead (:func:`paired_actions`): row
``t`` holds window ``t``'s attention mass and pressure, then window ``t + 1``'s.
Its predictor compares how active a kind of user is on either day, so the surge
is not given; it is what the comparison of the two days' mass amounts to.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

from beliefwm.news.windows import NewsWindows

ACTION_FEATURES: Final = ("attention_next", "attention_surge", "pressure_next")
SURGE: Final = ACTION_FEATURES.index("attention_surge")
WINDOW_NEWS: Final = ("attention", "pressure")
PAIRED_FEATURES: Final = (*WINDOW_NEWS, *(f"{name}_next" for name in WINDOW_NEWS))


def transition_actions(news: NewsWindows, *, shift: int = 0) -> NDArray[np.float32]:
    """``(K, 3)`` the action of each transition; the last row, without a target, is zero.

    Args:
        news: The news pooled per window.
        shift: Placebo offset; 0 is the real alignment.
    """
    count = news.mass.size
    values = np.zeros((count, len(ACTION_FEATURES)), dtype=np.float32)
    if count > 1:
        values[:-1, 0] = news.mass[1:]
        values[:-1, 1] = news.mass[1:] - news.mass[:-1]
        values[:-1, 2] = news.pressure[1:]
    if shift:
        values = values[(np.arange(count) - shift) % count]
    return values


def quiet_actions(actions: NDArray[np.float32], steps: NDArray[np.int64]) -> NDArray[np.float32]:
    """Every row replaced by the mean action over ``steps``: the news silenced.

    A model trained on these cannot tie any weight to the news, and forecasting
    with them gives the news-free volume.
    """
    quiet = np.broadcast_to(actions[steps].mean(axis=0), actions.shape)
    return np.ascontiguousarray(quiet, dtype=np.float32)


def paired_actions(news: NewsWindows, *, shift: int = 0) -> NDArray[np.float32]:
    """``(K, 4)`` each transition's news on both days; the last row repeats its own window.

    Args:
        news: The news pooled per window.
        shift: Placebo offset; 0 is the real alignment.
    """
    days = np.column_stack([news.mass, news.pressure]).astype(np.float32)
    following = np.concatenate([days[1:], days[-1:]])
    values = np.concatenate([days, following], axis=1)
    if shift:
        values = values[(np.arange(days.shape[0]) - shift) % days.shape[0]]
    return np.ascontiguousarray(values)


def quiet_paired(actions: NDArray[np.float32], steps: NDArray[np.int64]) -> NDArray[np.float32]:
    """Every day's news replaced by the mean news of the windows ``steps``: the news silenced.

    Both days of every row get the same news, so a model comparing the two days
    sees no difference the news could explain.
    """
    width = len(WINDOW_NEWS)
    mean = actions[steps, :width].mean(axis=0)
    quiet = np.broadcast_to(np.concatenate([mean, mean]), actions.shape)
    return np.ascontiguousarray(quiet, dtype=np.float32)
