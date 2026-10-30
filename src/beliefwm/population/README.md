# `beliefwm.population` — the population series

What every forecaster predicts: for each time window, how the active authors split into **opposes / neutral / supports** on the dataset's topic, and a finer 41-bin histogram of their stance on `[-1, 1]`. Built from the LLM stance scores of [`labeling`](../labeling/README.md); the world model itself never sees them.

```
population/
├── calibration.py  pooling the LLMs' scores and placing the class cut points
├── series.py       PopulationSeries and build_series: posts → one composition per window
└── load.py         load_series: a catalog dataset's series in one call
```

## How a series is built

1. **Pool the scorers.** Every finished score store of the dataset (up to four LLMs) is rank-normalised and averaged. Ranks drop each model's own calibration, which differs a lot (on texasgun Qwen's median is +0.34, Llama-3.1's −0.03), and averaging cancels part of each model's independent error.
2. **Cut into windows.** Fixed-width windows counted from the earliest post. Inside a window each author's posts are averaged first, so an author counts once however much they post. Windows with fewer than 30 authors are dropped.
3. **Place the class cut points.** Two cuts on the author means make the corpus split match the hand-labelled gold set's `random` stratum (texasgun 53.5 / 23.5 / 23.0); without a gold set, the corpus is split in thirds. The level of the series is thus anchored to hand labels, and only its movement comes from the models.
4. **Snap the cuts onto histogram bin edges**, so each class is a union of bins and the histogram summed by class is exactly the composition. A three-class forecast and a histogram forecast are then scored against one common truth. Snapping costs at most one bin of calibration (texasgun lands at 54.2 / 24.1 / 21.7).

A **step** is a window whose successor is the very next window; a transition across a dropped window is never treated as one step.

| Field | Shape | Meaning |
|---|---|---|
| `starts` | `(K,)` | window start, epoch seconds |
| `posts`, `users` | `(K,)` | posts and distinct authors per window |
| `mean`, `variance` | `(K,)` | of the author means |
| `counts`, `shares` | `(K, 3)` | authors and shares per class |
| `bin_counts`, `density` | `(K, 41)` | authors and shares per stance bin |
| `edges`, `thresholds` | `(42,)`, 2 | bin edges, the two cut points |

## Usage

```python
from beliefwm.data.catalog import get_dataset, utc_date
from beliefwm.population.load import load_series

series = load_series(get_dataset("texasgun"), "3h")
series.summary()  # 296 windows, 295 steps, cut points 0.122 / 0.4146
series.shares[:3]  # opposes / neutral / supports of the first windows
series.steps()  # source windows of every one-window transition

ruwar = load_series(get_dataset("ruwar"), "6h", since=utc_date("2022-01-01"))
```

ruwar needs `since`: its corpus holds a few back-filled posts from as early as 2009, which would otherwise start the windows years before the war. `models=[...]` pools a subset of the scorers; `min_users` changes the floor. `build_series` builds a series from any arrays of times, author codes and scores.

## Checked against the old code

Every array of the series (starts, posts, users, means, variances, class counts, shares, bin counts, edges, cut points) is identical to the old code's on texasgun at 3 hours, ruwar at 6 hours since 2022-01-01, and ukpolitics at 1 day (no gold set: thirds).

## Not here

The split-half author partition and the change decomposition the old code used for diagnostics, and the hierarchical "class masses on a borrowed shape" histogram, which none of the carried-over forecasters need.
