# `beliefwm.news` — news as an action on who shows up

In the earlier experiments news did not move what people think: once the composition's own persistence was accounted for, the stance shares barely reacted to it. What it moved was **how many people post**. On the corpora where news and posts cover the same story, a surge of coverage brings a larger, different crowd. This package turns a news feed into that signal and decides, from training data only, whether a corpus's news is worth listening to.

```
news/
├── windows.py   the LLM's per-article reactions pooled per window
├── actions.py   one action per transition; the placebo; the silenced action
├── volume.py    calendar, the closed-form volume head, the news gate
└── load.py      a catalog dataset's feed, windowed like its series
```

## From articles to actions

Each article of a feed (or each GDELT day) has the LLM's expected opinion shift (`direction`) and expected attention (≥ 1); see [`labeling`](../labeling/README.md) for how they are produced and [`data`](../data/README.md) for which feeds a dataset has. An article weighs `attention − 1`, so one nobody would talk about counts for nothing. Per window:

- **mass** = `log(1 + Σ weights)`: how much the window's news would be talked about;
- **pressure** = the weighted mean direction (0 without news).

The **action** of the transition `t → t+1` is three numbers about the *target* window: its mass, its mass minus the source window's (the **surge**), and its pressure. This is a what-if reading ("given tomorrow's news, how many people post tomorrow?"), not a forecast from today's news: earlier tests found that news explains the same window's activity, not the next one's. The **placebo** shifts the actions circularly by `shift` windows: same values, wrong days.

BeliefWMv3 and BeliefWMv4 read the news of **both** windows instead (`paired_actions`): row `t` holds window `t`'s mass and pressure, then window `t+1`'s. Their predictors compare the two days, so the surge is not given. When the gate closes, `quiet_paired` gives both days of every row the training mean of the first day, so the model sees no difference the news could explain. In the evaluation `PairedNewsGate` (in `evaluation.participation`) takes the decision of the ordinary gate and hands out the paired news.

## The volume head and the gate

The closed-form volume head is

```
log N[t+1] − log N[t] = k0 − a·log N[t] + h·c[t+1] + g·surge[t]
```

with `c[t+1]` the target window's calendar phase (sine and cosine of the day and of the week). Only the surge enters, never the level: how much a story is covered drifts with its phase, while a jump in coverage is what brings people in. It is fitted by ridge least squares (`1e-3`, intercept unpenalised).

The **gate** keeps the news term only if, on the training steps alone, blocked cross-validation (five contiguous blocks, each held out once) finds the head with the surge better than without it, **and** the fitted push `g` is positive. Otherwise the news is switched off: the closed-form head drops the term, and [`BeliefWMv2`](../model/README.md) is trained and run on the training-mean action instead (`quiet_actions`), so the news cannot shape a single weight. Blocks, not a forward chain, because a chain validates only the training block's tail, which a quiet stretch can leave without news to judge by.

## Usage

```python
from beliefwm.data.catalog import get_dataset
from beliefwm.news.actions import transition_actions
from beliefwm.news.load import load_news
from beliefwm.news.volume import fit_gated_volume_head, volume_inputs
from beliefwm.population.load import load_series

spec = get_dataset("ukpolitics")
series = load_series(spec, "1d")
news = load_news(spec, "coling", series)  # NewsWindows(pressure, mass)
actions = transition_actions(news)  # (K, 3) float32
steps = series.steps()[:82]
head = fit_gated_volume_head(volume_inputs(series.users, series.starts, actions, steps))
head.news_open  # True on r/ukpolitics 2022
```

## Checked against the old code

On ukpolitics (COLING news), ukpolitics2019 (GDELT share) and russophobia (COLING news), daily windows: the per-window mass and pressure, the actions and the placebo actions (shift = half the series), and in every fold the gated head's coefficients and the training-mean action — 72 arrays, bit for bit. The gate opens in every fold on the real news of the two UK corpora and stays shut on every placebo and on russophobia.
