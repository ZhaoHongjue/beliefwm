# `beliefwm.v6` — BeliefWMv6: stance prototypes and how their shares move

A belief world model built on soft clustering. A linear encoder turns a tweet's language-model embedding into a belief vector; `K` learned prototypes are directions of that space, and every belief is assigned softly to them. The crowd of a time window is described by its **composition**: the mean assignment of the users active in it. A small predictor carries a state across windows and forecasts the coming compositions. No stance label is used anywhere in training.

```
v6/
├── data.py      a corpus cut into windows of user-windows ("slots"), and every user's retweets
├── model.py     BeliefWMv6: linear encoder, slow copy, prototypes; CompositionPredictor
├── fit.py       training: a batch of users (person loss) and runs of windows (dynamics loss)
├── evaluate.py  readings of a trained model and their scores
├── selfsup.py   person losses without prototypes: contrastive, JEPA, invariance + RDMReg / SIGReg
└── report.py    the figures and the HTML report
```

Scripts: `scripts/run_belief_wm_v6.py` (train one model and print every score; `--fold k` for the expanding folds), `scripts/run_belief_ssl.py` (the prototype-free person losses), `scripts/report_belief_wm_v6.py` (the report of a saved model), and for the news tests `scripts/embed_news.py`, `scripts/fetch_gdelt_gkg.py` and `scripts/build_gdelt_news.py`. It reads the reaction tables and Qwen3 embeddings of [`reactions`](../reactions/README.md).

## The model

**Data.** Time is cut into 3-hour windows. A *slot* is one user in one window: everything they posted or retweeted in it. A window's crowd is its slots.

**Encoder and prototypes.** `b = W e`, one linear map from the 1024-d embedding (centred on the training items, unit length) to 16 dimensions. `K = 8` prototypes; a belief goes to them by `softmax(cos(b, c_k) / 0.1)`. A slot's belief is the mean belief of its items, and a window's composition `pi` is the mean assignment of its slots.

**Person loss** (what makes the prototypes stances). For a batch of 1,024 users, each user's retweets are cut into two disjoint halves of 16 items. One half goes through the encoder and predicts the other half's assignment, which is read by a slowly moving copy of the encoder (momentum 0.99) and balanced over the batch with Sinkhorn so that every prototype holds the same share of users. The topic of the day cannot tell two people apart; a stance can.

**Predictor.** In centred log-ratio coordinates, a window's composition is a noisy reading of a state `s`, the conversation's deviation from its usual composition:

```
y_t      = clr(pi_t) - usual
P_t^-    = rho^2 * P_{t-1} + q               how uncertain the state is before the window
g_t      = P_t^- / (P_t^- + r / N_t)         how much a window of N_t users is trusted
s_t      = (1 - g_t) * rho * s_{t-1} + g_t * y_t
P_t      = (1 - g_t) * P_t^-
clr(pi_{t+h}) = usual + rho^h * s_t
```

This is a Kalman filter with one variance for all coordinates: the state moves with noise `q` per window and a window of `N` users reads it with noise `r / N`. Four things are learned: the usual composition, how much of a deviation survives one window (`rho`), and the two noises. `P` gives every forecast an uncertainty. With `P^-` frozen the gain is `N_t / (N_t + n0)`, `n0 = r / P^-` (`--gain count`, the default until 2026-11-14). The dynamics loss is the KL divergence of the forecast from the next window's composition as the slow encoder reads it. **It trains the predictor only**: its gradient is stopped before the encoder and the prototypes (see the ablation).

## How to run

```bash
uv run python scripts/run_belief_wm_v6.py --save outputs/v6/final     # train on days < 115, save model and scores
uv run python scripts/report_belief_wm_v6.py outputs/v6/final        # figures + report.html in outputs/v6/final/report
uv run python scripts/run_belief_wm_v6.py --fold 0 --seed 0          # one of the five expanding folds
uv run python scripts/run_belief_wm_v6.py --dataset russophobia --untimed --fold 0   # the other corpus
uv run python scripts/run_belief_wm_v6.py --baseline v1 --fold 0     # BeliefWMv1 on the same windows
uv run python scripts/run_belief_wm_v6.py --gain count --fold 0      # the steady-state gain N / (N + n0)
scripts/run_belief_wm_v6_folds.sh s_main "0 1 2" --dump outputs/v6/days   # daily and window series of every fold
uv run python scripts/stance_belief_wm_v6.py outputs/v6/days/s_main  # forecasts of the LLM stance histogram
```

`--untimed` also gives the person loss the retweets that have no time of their own, dated by the window of the retweeted item (most retweets of `russophobia`).

One model trains in about four minutes on one RTX 2080 Ti.

## Results on `uk_liz_truss` (2026-11-14)

Protocol: 166 days from 2022-06-01. Five expanding folds: the first 83 days train the first model, the rest is five test blocks, and fold `k` trains from scratch on everything before its block (embedding centre, retweets, predictor). The main model and every ablation of a mechanism that is in the model have three seeds over the same five folds; the sweeps of K and of the belief dimension and the rejected ideas have one (seed 0) (`scripts/run_belief_wm_v6_folds.sh`, pooled by `scripts/tabulate_belief_wm_v6.py`). Stance scores are used for scoring only.

### What the prototypes are

Read on the model trained on the days before 2022-09-24 (`outputs/v6/final/report/report.html`, with the map of users, the daily composition and the forecasts as figures). Users are placed from their retweets **without** any camp hashtag, so a camp is never read off its own tag; the numbers are how many times more of a camp sits on a prototype than of all users.

| Prototype | Mean LLM stance of its users | Who is there |
|---|---|---|
| P1–P4 | −0.46 to −0.43 | the anti-government majority: "Tories out" 1.2–1.4×, strikes/left 1.2–1.6×, rejoin EU 1.1–1.3×. P1 is the `#ToriesOut<n>` chain posters (×5), P4 the Labour-conference crowd; the four are otherwise hard to tell apart |
| P5 | −0.39 | Scottish independence 5.5× (`#snp22` ×8.9, `#scottishindependence` ×7.0) |
| P6 | −0.32 | the largest and mildest: politics-watchers (`#timesradio`, `#waughonpolitics`), "for Sunak" 1.6× |
| P7 | +0.36 | the populist right: "for Johnson" 10.8×, "for Truss" 7.4× (`#bringbackboris` ×10.6, `#gbnews` ×10.2, `#neverrishi` ×10.2) |
| P8 | +0.46 | Truss's supporters: "for Truss" 7.6×, "for Johnson" 5.4× (`#lizforleader` ×8.5) |

The balanced assignment gives every prototype the same share of users, so the large anti-government majority is cut into four near-copies (P1–P4). That is the price of the constraint that keeps the prototypes from collapsing (see "no Sinkhorn balance" below).

### Stances, not topics

`user stance R2`: cross-validated ridge R2 of a user's mean LLM stance from their mean prototype assignment (users with at least 5 scored items in the period), on the training period and on the unseen test block. `same half`: how often two random halves of a user's retweets land on the same prototype (chance from the prototypes' sizes). `NMI with topics`: normalised mutual information between an item's prototype and its cluster among 30 k-means clusters of the raw text embeddings. `stance inside topics`: share of the items' stance variance the prototypes explain after the topic clusters' means are taken off.

| Variant | seeds | user stance R2, seen period | unseen block | same half of a user's retweets (chance) | NMI with topics | stance inside topics | prototypes in use |
|---|---|---|---|---|---|---|---|
| **BeliefWMv6** | 3 | 0.658 | 0.408 | 0.46 (0.17) | 0.053 | 0.079 | 6.7 |
| no person loss (the encoder stays as initialised) | 3 | 0.183 | 0.138 | 0.49 (0.46) | 0.081 | 0.006 | 3.8 |
| text only: PCA beliefs, k-means prototypes | 3 | 0.280 | 0.286 | 0.50 (0.43) | 0.448 | 0.007 | 3.4 |
| no Sinkhorn balance | 3 | 0.105 | 0.228 | 1.00 (1.00) | 0.209 | 0.004 | 1.0 |
| no slow encoder (momentum 0) | 3 | 0.644 | 0.385 | 0.46 (0.17) | 0.050 | 0.074 | 6.7 |
| MLP encoder (256 hidden) | 3 | 0.656 | 0.386 | 0.46 (0.18) | 0.042 | 0.069 | 6.6 |
| 6 retweets per half instead of 16 | 3 | 0.609 | 0.317 | 0.28 (0.15) | 0.036 | 0.057 | 7.2 |
| dynamics loss reaches the encoder | 3 | 0.652 | 0.393 | 0.43 (0.17) | 0.054 | 0.075 | 6.9 |
| K = 4 | 1 | 0.603 | 0.309 | 0.62 (0.30) | 0.040 | 0.056 | 3.6 |
| K = 6 | 1 | 0.646 | 0.376 | 0.51 (0.20) | 0.046 | 0.073 | 5.5 |
| K = 12 | 1 | 0.654 | 0.402 | 0.38 (0.13) | 0.056 | 0.080 | 9.2 |
| K = 16 | 1 | 0.659 | 0.427 | 0.34 (0.11) | 0.055 | 0.085 | 11.8 |
| 8-d beliefs | 1 | 0.637 | 0.363 | 0.41 (0.16) | 0.050 | 0.077 | 6.8 |
| 32-d beliefs | 1 | 0.652 | 0.396 | 0.49 (0.18) | 0.046 | 0.080 | 6.5 |

- **The person loss is what makes stances.** Text alone (PCA + k-means) gives prototypes that are the topics (NMI 0.45) and say nothing about stance inside a topic (0.007); with the person loss the prototypes are almost unrelated to the topics (0.05) and carry stance inside them (0.079).
- **Sinkhorn balance is necessary**: without it every user goes to one prototype.
- **16 retweets per half instead of 6** is the largest gain on unseen data (0.32 to 0.41): six retweets are too noisy a reading of a person.
- **The slow encoder helps a little** (0.385 to 0.408 on unseen data, and a steadier forecast across seeds); **an MLP encoder is no better than the linear one** (0.386 against 0.408 on unseen data), so the linear map is kept: it is simpler, its axes can be read, and it does not score lower.
- **Letting the dynamics loss reach the encoder changes nothing** for the representation (0.393 against 0.408), so it is kept out: the encoder is then independent of the predictor.
- More prototypes read stance slightly better on unseen data (K = 16: 0.427) but each is less of a person's own (same half 0.34 against 0.46); 8 is the compromise. 16 dimensions are enough.

### Dynamics

Day-ahead: at the end of day `d` the model forecasts the composition of the whole day `d + 1` (its state decays through the day's eight windows; the windows are weighted by the usual share of a day's users). KL divergence of the forecast from the observed composition, weighted by users, pooled over the folds. Baselines in the model's own space: persistence (today's composition), the training mean, and a daily reversion (an AR(1) pull of today's composition toward the training mean, fitted on the training days).

| Variant | seeds | day-ahead KL | vs persistence | vs daily reversion | vs mean | next-window KL (persistence) |
|---|---|---|---|---|---|---|
| **BeliefWMv6** | 3 | 0.0075 ± 0.0002 | +29% (0.0106) | +15% (0.0088) | +49% (0.0147) | 0.0088 (0.0099) |
| steady-state gain `N / (N + n0)` | 3 | 0.0075 ± 0.0002 | +29% (0.0106) | +15% (0.0088) | +49% (0.0147) | 0.0088 (0.0099) |
| one gain for every window | 3 | 0.0079 ± 0.0002 | +25% (0.0106) | +10% (0.0088) | +46% (0.0147) | 0.0088 (0.0099) |
| no state: last window only (gain 1) | 3 | 0.0086 ± 0.0004 | +19% (0.0106) | +2% (0.0088) | +42% (0.0147) | 0.0088 (0.0099) |
| daily windows | 3 | 0.0092 ± 0.0003 | +16% (0.0110) | -1% (0.0091) | +40% (0.0152) | 0.0092 (0.0110) |
| trained 1 to 8 windows ahead | 1 | 0.0075 | +32% (0.0109) | +16% (0.0089) | +45% (0.0136) | 0.0093 (0.0102) |
| drifting usual composition (one gain) | 1 | 0.0083 | +24% (0.0109) | +7% (0.0089) | +39% (0.0136) | 0.0090 (0.0102) |
| dynamics loss reaches the encoder | 3 | 0.0079 ± 0.0008 | +26% (0.0107) | +13% (0.0090) | +49% (0.0155) | 0.0087 (0.0094) |
| no slow encoder (momentum 0) | 3 | 0.0082 ± 0.0007 | +27% (0.0111) | +12% (0.0092) | +48% (0.0156) | 0.0092 (0.0103) |
| MLP encoder (256 hidden) | 3 | 0.0100 ± 0.0010 | +20% (0.0126) | +10% (0.0111) | +56% (0.0227) | 0.0098 (0.0110) |
| no person loss (random encoder) | 3 | 0.0287 ± 0.0024 | +19% (0.0356) | +7% (0.0309) | +49% (0.0567) | 0.0211 (0.0231) |
| text only (PCA, k-means) | 3 | 0.0517 ± 0.0016 | +17% (0.0621) | +9% (0.0567) | +65% (0.1486) | 0.0364 (0.0391) |

- The model beats **persistence by 29%, the training mean by 49% and the daily reversion by 15%**, with a seed spread of 0.0002.
- **Where the gain over the daily reversion comes from**: 3-hour windows (daily windows give exactly the daily reversion), a state carried across windows (0.0086 without it, 0.0079 with it), and trusting a window by its number of users (0.0079 to 0.0075); each step is larger than the seed spread, three seeds each. KL values of variants with another encoder are in another space, so compare their gains over the baselines, not the KL itself. Windows differ a hundredfold in size; one gain cannot weigh a night window of thirty users and a peak window of three thousand.
- The first four rows are with the Kalman gain as the default (rerun 2026-11-14); the rows below them were run with the steady-state gain, which forecasts the same (0.00746 against 0.00752) and does not touch the encoder.
- What the predictor learned: a deviation keeps 0.88 per 3 hours (half-life about 16 hours); with the steady-state gain a window of about 134 users counts as much as the state before it.
- Forecast error by horizon (figure `horizons.png` of the report): the model is below both the last window and the training mean at every horizon from 3 to 48 hours.

### What was tried and is not in the model

Each of these was meant to solve a specific problem; none earned its place.

| Idea | Problem it was meant to solve | Result |
|---|---|---|
| News tilting the composition (COLING feed: LLM direction, attention) | the news as a condition of the dynamics | same as the news shifted to wrong days |
| News placed in the belief space by the encoder (COLING feed, 8,437 articles) | news content rather than three numbers | −1.0% KL in the same window, better than 12 of 12 placebos; nothing when lagged |
| The same with 56,320 UK news titles from GDELT (median 33 per window) | the COLING feed is thin and mostly not about UK politics | −0.7% in the same window (12 of 12 placebos); nothing when lagged; count and tone nothing |
| A usual composition per time of day | a daily rhythm of who is online | no gain |
| A slowly drifting usual composition | the usual composition of the test period differs from the training period's | worse (0.0083) |
| Training 1 to 8 windows ahead | the model is trained one window ahead and scored a day ahead | 0.0075 against 0.0076 with one gain, inside the seed spread |
| Separate decay for deviations carried by fresh and by old tweets | a new viral tweet may last longer than a dying one | −0.4% |
| A decay of its own for every prototype; a full transition matrix | camps may fade at different speeds or set each other off | −0.1%; the matrix is worse (+9%) |
| Tweet volume (level, change) tilting the composition | surges may bring one camp more than another | within ±0.5% |
| The dynamics loss shaping the encoder | a belief space made to be predictable | no gain for the representation (above) |

### News as a condition, on the day level (`--news`)

The 3-hour tests above ask too much of the news' timing. A coarser test: tilt the day-ahead forecast toward the composition of the target day's news, `clr(forecast) + gain × clr(news of that day)`, where the news titles are read by the same encoder and prototypes and the one gain is fitted on the training days. This is a what-if on the news of the day being forecast, not a forecast from earlier news (yesterday's news does not help). Placebo: the same news shifted to 14 wrong days. Three seeds, five folds:

| Feed | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | pooled | wrong days, pooled |
|---|---|---|---|---|---|---|---|
| GDELT UK titles (56,320) | 0.0% | −0.1% | −3.9% | −4.3% | −5.2% | −2.6% (each seed: −3.3, −2.8, −1.7) | +0.6% |
| COLING feed (8,437) | −3.8% | +0.4% | −7.4% | +8.6% | +6.9% | +1.1% | +0.2% |

(change of the day-ahead KL; negative is better.) With the GDELT titles the tilt never hurts, its fitted gain grows as the training period comes to include the Truss government (0.01 to 0.11), and in the last three folds it beats nearly every wrong-day shift. With the COLING feed it does not hold. So there is a small, real same-day relation between what the UK news is about and who speaks, visible only with the larger feed and only once the training period includes the crisis; at 2.6% it is too small and too feed-dependent to be made a part of the model, and it is kept as an evaluation (`news_tilt` in `evaluate.py`).

On the daily level the only other relation of the GDELT news to the tweets that stands against wrong-day placebos is the number of articles naming Liz Truss with the number of tweets on the same day (r = 0.22 for the changes); news tone does not go with the stance of the tweets, and yesterday's news goes with nothing today. So on this corpus the news says how busy a day is, not who speaks.

## Results on `russophobia` (2026-11-14)

Same model, same settings, same protocol: 240 days from 2022-04-29, five expanding folds, three seeds. The corpus is about ten times thinner (about 500 active users a day) and most of its retweets have no time, hence `--untimed`.

| | stance R² seen | unseen | NMI with topics | same half (chance) |
|---|---|---|---|---|
| BeliefWMv6 | 0.541 | 0.366 | 0.179 | 0.70 (0.15) |
| PCA of the text embeddings | 0.203 | 0.133 | 0.395 | 0.50 (0.25) |
| without the person loss | 0.086 | 0.039 | | |
| timed retweets only | 0.368 | 0.146 | | |

Without the Sinkhorn balance the prototypes collapse, as on `uk_liz_truss`. The prototypes of the final model split the pro-Russian side (Zakharova, denazification, Russian place names) from the pro-Ukrainian side (genocide of Ukrainians, stand with Ukraine, NAFO), with the Ethiopia / Eritrea accounts on a prototype of their own (`outputs/v6/final_russophobia/report`).

Day-ahead KL 0.0440 ± 0.0028: 29% below persistence, 4% below the daily reversion, 28% below the training mean. The three parts of the predictor each count as on the other corpus: constant gain 0.0467, no carried state 0.0489, daily windows 0.0515. The margin over the daily reversion is small here; with 500 users a day the windows are noisy.

News, on the day level (as in the section above; change of the day-ahead KL, negative is better):

| Feed | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | pooled | wrong days, pooled |
|---|---|---|---|---|---|---|---|
| GDELT titles on Russia / Ukraine (70,058) | −1.2% | −1.9% | −1.3% | −1.4% | −0.5% | −1.2% | +0.1% |
| the corpus' own feed (10,659) | −1.7% | +2.7% | +1.7% | −0.1% | +0.4% | +0.4% | +0.0% |

The GDELT tilt helps in every fold and beats nearly every wrong-day shift in the three middle folds, so the same small same-day relation as on `uk_liz_truss` is there, again only with the larger feed, and again too small (1.2%) to be a part of the model.

## Other distances, the Kalman form and the LLM stance (both corpora, 2026-11-14)

Five folds, three seeds, as above.

### Sliced Wasserstein and MMD of the day-ahead forecast

The KL divergence treats the prototypes as unrelated classes. Two distances that know where the prototypes lie: a composition is a distribution with mass `pi_k` at the unit prototype `c_k`; the sliced Wasserstein-1 distance (256 directions, exact on each) and the MMD (Gaussian kernel, width the median distance between prototypes) of the forecast from what came (`sliced_wasserstein_rows`, `mmd_rows`).

| Day-ahead | KL | SWD | MMD |
|---|---|---|---|
| `uk_liz_truss`: BeliefWMv6 | 0.0075 | 0.0111 | 0.0269 |
| vs persistence | +29% | +15% | +15% |
| vs daily reversion | +15% | +5% | +6% |
| vs training mean | +49% | +26% | +26% |
| `russophobia`: BeliefWMv6 | 0.0440 | 0.0264 | 0.0659 |
| vs persistence | +29% | +16% | +17% |
| vs daily reversion | +4% | +1% | +1% |
| vs training mean | +28% | +18% | +18% |

The order is the same under the three distances and the model beats persistence and the mean in all 15 runs of both corpora. Its margin over the daily reversion shrinks under the geometric distances (on `uk_liz_truss` 12 of 15 runs, on `russophobia` 8 or 9 of 15): part of the KL margin is mass moved between prototypes that lie close.

### The predictor as a Kalman filter (the default) against its steady state (`--gain count`)

The count gain is the steady state of a Kalman filter. With a state that follows `s_t = rho * s_{t-1} + noise(q)` and a window that reads it as `y_t = s_t + noise(r / N_t)`:

```
P_t^- = rho^2 * P_{t-1} + q
g_t   = P_t^- / (P_t^- + r / N_t) = N_t / (N_t + r / P_t^-)
s_t   = (1 - g_t) * rho * s_{t-1} + g_t * y_t
P_t   = (1 - g_t) * P_t^-
```

so `n0 = r / P^-` with `P^-` frozen. The Kalman gain carries `P` (one variance for all coordinates), which grows through windows that are not read. It is trained by the same KL loss; that loss fixes only `q / r`, and the common scale of the two is set afterwards in closed form, as the mean squared one-step z-score of the training windows (`CompositionPredictor.set_scale`; the forecasts do not change).

| | `uk_liz_truss`: count gain | Kalman | `russophobia`: count gain | Kalman |
|---|---|---|---|---|
| day-ahead KL | 0.00752 | 0.00746 | 0.04400 | 0.04397 |
| day-ahead SWD | 0.01106 | 0.01102 | 0.02642 | 0.02641 |
| next-window KL | 0.00879 | 0.00881 | 0.03599 | 0.03604 |
| inside the 90% interval, next window | | 91% | | 93% |
| inside the 90% interval, next day | | 94% | | 87% |
| inside the 50% interval, next window | | 64% | | 60% |
| spread of the z-scores, next window / day | | 0.98 / 0.81 | | 0.91 / 0.99 |

- **The point forecasts are the same** (within 1%, 7 to 9 of 15 runs each way): with a window every three hours and few gaps, `P` sits at its steady value.
- **The stated uncertainty is usable**: the 90% interval of the next window holds 91% and 93% of the test readings, in every fold between 87% and 94%. The day's interval is derived from the window parameters and is rougher (94% and 87%; on `russophobia` between 80% and 92% over the folds). The 50% interval is too wide on `uk_liz_truss`: the errors have a sharper peak and heavier tails than a Gaussian.
- `russophobia` has three times the process noise of `uk_liz_truss` (0.041 against 0.012): its state itself moves more, beyond its windows being smaller.
- Fitted offline on the same compositions, a Kalman filter trained by its likelihood is not steadily better (+2.6% and −2.0% day-ahead KL), and reading noise by prototype from the multinomial variance of the clr coordinates is worse (+1.4% and −3.8%).
- The report of a Kalman model has one more figure, `surprise.png`: the root mean square z-score of every day against the line 19 of 20 days should stay below (`outputs/v6/final_kalman/report`, `outputs/v6/final_russophobia_kalman/report`). On `uk_liz_truss` (one model, trained on the days before the mini-budget) 8% of the days are above the line; the largest are 27 June and 4 July, and the days Truss won (5 September) and of the mini-budget, while the days Kwarteng was sacked and Truss resigned are not above it: the composition of who spoke did not jump on them. On `russophobia` 15% are above the line (its day intervals are too narrow), the largest 26 June and 3 September.

The Kalman gain is the default since 2026-11-14. The predictor's ablations were rerun with it on both corpora (constant gain, no state, daily windows; three seeds, five folds) and give the same numbers to the last digit shown: `uk_liz_truss` 0.0079, 0.0086, 0.0092 and `russophobia` 0.0467, 0.0489, 0.0515 against 0.0075 and 0.0440. The encoder's ablations were not rerun: the dynamics loss does not reach the encoder, so the gain cannot change them.

### Forecasting the crowd's LLM stance (`scripts/stance_belief_wm_v6.py`)

The target follows the v1 protocol: the histogram of the LLM stance of a period's speakers (20 bins on `[-1, 1]`), scored by Wasserstein-1 in stance units, MMD (Gaussian kernel, width 0.25) and the squared error of the mean stance. The histogram is exactly a mixture over the prototypes, `H_t(b) = sum_k q_t(k) f_t(k, b)`: who speaks times how each prototype's speakers speak. The forecast (`beliefwm.v6.stance`) keeps a state of `f` per prototype, filtered like the composition (`g = N / (N + n0)`, decay toward the prototype's training histogram; both numbers chosen on the training rows), and mixes the states by the composition the model forecasts. The stance scores enter this readout only. Baselines: the histogram before (`persistence`), the training histogram (`constant`), the one before blended toward the training histogram (`renewed`, the blend chosen on the training rows), and the same filter with the crowd as one group (`population filter`).

| Next day, W1 (change against `renewed`, runs won of 15) | `uk_liz_truss` | `russophobia` |
|---|---|---|
| persistence | 0.0879 (−3.8%) | 0.1806 (−8.0%) |
| constant | 0.1128 (−33.3%) | 0.2083 (−24.6%) |
| renewed | 0.0846 | 0.1671 |
| population filter | 0.0809 (+4.4%, 12) | 0.1564 (+6.4%, 12) |
| prototype filter × model forecast | 0.0823 (+2.7%, 11) | 0.1538 (+8.0%, 12) |
| prototype filter × today's composition | 0.0870 (−2.8%, 4) | 0.1575 (+5.7%, 12) |
| prototype filter × the composition that came (bound) | 0.0802 (+5.2%, 12) | 0.1412 (+15.5%, 12) |

| Next window, W1 | `uk_liz_truss` | `russophobia` |
|---|---|---|
| persistence | 0.0772 (−3.1%) | 0.1415 (−3.4%) |
| renewed | 0.0748 | 0.1369 |
| population filter | 0.0739 (+1.3%, 12) | 0.1326 (+3.1%, 15) |
| prototype filter × model forecast | 0.0741 (+1.0%, 13) | 0.1353 (+1.2%, 11) |
| prototype filter × the composition that came (bound) | 0.0711 (+5.0%, 15) | 0.1220 (+10.9%, 15) |

- **Filtering beats the baselines** by 3% to 8% a day ahead (11 or 12 of 15 runs) and by 1% to 3% a window ahead; MMD and the mean stance go the same way (the mean stance error of the next day falls by 7% to 11%).
- **The prototypes add nothing steady to it**: one state for the whole crowd does as well (better on `uk_liz_truss`, a little worse a day ahead on `russophobia`). The gain is the filter's.
- **The model's composition forecast is worth more than today's composition** (−2.8% to +2.7% on `uk_liz_truss`, +5.7% to +8.0% on `russophobia`), and the composition that came is worth 5% to 15%: the prototypes hold information about the stance histogram that the day-ahead composition forecast does not reach.
- A fixed histogram per prototype (no state) is as bad as `constant`, and stays bad with the composition that came: how a prototype's speakers speak changes from day to day.
- **How much room there is.** Resampling a test day's users gives a floor of the day-ahead W1 of 0.008 (`uk_liz_truss`) and 0.027 (`russophobia`): with users taken as independent, the daily changes are far beyond sampling noise. But a day's histogram rests on about 70 effective tweets (the ten largest hold three in ten of its events); resampling tweets with all who posted or retweeted them gives 0.055 and 0.081 against a persistence of 0.084 and 0.131 on the same event-level histograms. About two thirds of the baseline's error is which tweets took off that day.

## Results on `ruwar` and whether single users move (2026-11-15)

`ruwar` is the Russia–Ukraine war on Twitter: 1,109,399 items, 881,852 users, 2,345,843 timed retweets (matched back to their tweet by text; the raw files carry no retweeted id), LLM stance for 77% of the items. Its tables carry no language, so all items are kept (about 92% Latin script), and its volume is capped near 20,000 events a day. The files of `incas2:outputs/reactions/ruwar` lie flat; link `tables.npz` and `texts.jsonl` into a `tables/` folder. Day 0 is 2022-02-22; `--skip-days 38` starts on 1 April, after the weeks of the invasion.

```bash
scripts/run_belief_wm_v6_folds.sh rp_apr "0 1 2" --dataset ruwar --skip-days 38 --dump outputs/v6/days
uv run python scripts/stance_belief_wm_v6.py outputs/v6/days/rp_apr
uv run python scripts/drift_belief_wm_v6.py --dataset ruwar
```

**The LLM stance.** On all three corpora a post is rated 1 to 5 by a language model (the probability-weighted mean rating, mapped to `[-1, 1]`). One model's score is heaped at −1, 0 and +1 everywhere (its mean top probability is 0.96 to 0.98). `llm_stance.npy` of `uk_liz_truss` and `russophobia` is the mean of four models' ranks (`beliefwm.population.calibration.ensemble_scores`): smooth, but a rank within the corpus, so 0 is not "neutral" and values do not compare across corpora. `ruwar` first had one model's raw score (46% of the items at 0.00, 20% at +1.00; kept as `llm_stance_qwen14.npy`); the numbers below use the same four-model rank pooling as the other two (`llm_stance_pooled.npy`, correlation 0.84 with the single model). The only human check is 250 single-rater posts of `ruwar`: on its 200 random ones the single model has Spearman 0.47, sign accuracy 0.74 and kappa 0.51. The other two corpora have none.

Five folds, three seeds, from 1 April (122 days; in brackets from 22 February, 160 days, where it differs in kind):

| | 8 prototypes | 16 prototypes |
|---|---|---|
| user stance R² from the prototype shares, unseen period | 0.304 | 0.441 |
| user stance R² from the 16-d belief, unseen period | 0.466 | 0.504 |
| the same two with one model's raw score | 0.248, 0.393 | 0.379, 0.426 |
| halves of a user on the same prototype | 0.64 | 0.52 |
| NMI of prototypes with topics | 0.128 | 0.145 |
| day-ahead KL vs persistence (runs won of 15) | +27% (12) | +20% |
| vs daily reversion | +6% (10) (from 22 February: −4% (6)) | 0% (8) |
| vs training mean | +32% (15) | |
| day-ahead SWD vs daily reversion | +1% (9) | |
| seed spread of the day-ahead KL | 0.0001 (from 22 February: 0.0013) | |
| inside the 90% interval, next window / day | 91% / 88% | |
| stance histogram a day ahead, W1: `renewed` | 0.0552 | |
| population filter | 0.0508 (+8%, 9 of 15) | |
| prototype filter × model | 0.0507 (+8%, 9 of 15) | |

- **The belief space reads stance as on the other corpora** (0.47 from the belief; `uk_liz_truss` 0.52, `russophobia` 0.38), **eight prototypes read it less well** (0.30 against 0.41 and 0.37; the R² quoted in the sections above is the one from the prototype shares).
- **More prototypes read stance better and forecast worse**: with one model's score the R² from the shares is 0.15, 0.25, 0.38, 0.44 for 4, 8, 16, 32 prototypes while the margin over the daily reversion goes +8%, +6%, 0%, −6% (4 and 32: one seed). Smaller prototypes are noisier readings of a window.
- **The forecast depends on the training period.** With the invasion weeks in it the usual composition is learned wrong, the seeds disagree and the daily reversion is better. From April the model is ahead of it by 6% in KL but by 1% in SWD and MMD, as on `russophobia`; one fold of five is still lost.
- **The stance histogram is forecast 8% better than the best simple baseline** a day ahead, in 9 of 15 runs (with the heaped single-model score: 10%, 15 of 15); again the prototypes add nothing to the filter of the whole crowd.

**Single users hardly move** (`scripts/drift_belief_wm_v6.py`: a user's mean LLM stance in the 14 days before a boundary against the 14 days after, users with 8 scored timed retweets on each side, against 40 shuffles of the same retweets):

| | users tested | beyond their own shuffles (5% when nobody moves) | median shift (shuffled) |
|---|---|---|---|
| `uk_liz_truss` | 4,217 | 8.7% | 0.11 to 0.14 (0.11 to 0.13) |
| `ruwar` | 15,915 | 9.9% | 0.08 to 0.11 (0.09 to 0.11) |

(`russophobia` has too few timed retweets for the test.) About one user in twenty moves beyond noise, by little. The crowd's composition changes mostly by who speaks, which is why the dynamics are a filter on the crowd and why a person loss on time-ordered halves would have no drift to learn. This agrees with the person-level work on `incas2` (`src/beliefwm/userwm`, `src/beliefwm/personwm`): no learned person-level predictor beat "the user stays where they were" on unseen periods.

## The person loss: slow encoder, SwAV, time-ordered halves, soft balance (2026-11-15)

The person loss is SwAV's with one addition. Like SwAV it predicts the Sinkhorn-balanced prototype assignment of one view from the other, and the training loop swaps the two halves every step; unlike SwAV the target half is read by a slow copy of the encoder. `--momentum 0` drops the slow encoder, `--swav` is SwAV itself (both directions in one step, no slow encoder anywhere). Five folds, three seeds:

| | `uk_liz_truss`: default | no slow encoder | SwAV | `russophobia`: default | no slow encoder | SwAV | `ruwar` from April: default | no slow encoder | SwAV |
|---|---|---|---|---|---|---|---|---|---|
| user stance R², unseen period, prototype shares | 0.408 | 0.385 | 0.385 | 0.366 | 0.379 | 0.365 | 0.248 | 0.282 | 0.264 |
| the same from the belief | 0.521 | 0.510 | 0.509 | 0.384 | 0.385 | 0.372 | 0.393 | 0.405 | 0.385 |
| day-ahead KL vs daily reversion (runs won of 15) | +15% (12) | +13% (11) | +12% (11) | +4% (11) | +4% (11) | +4% (11) | +6% (10) | +5% (9) | +1% (8) |
| seed spread of the day-ahead KL | 0.0002 | 0.0007 | 0.0007 | 0.0028 | 0.0023 | 0.0021 | 0.0001 | 0.0003 | 0.0006 |

**The slow encoder does not change the representation** (differences within 0.03, in both directions) **and steadies the forecast a little**: the compositions the predictor reads are smoother. It stays the default; SwAV and no slow encoder cannot be told apart.

Two changes of the person loss were tried on the default model and are not adopted (the options stay):

| | `uk_liz_truss`: default | time-ordered halves | `russophobia`: default | time-ordered | `ruwar` from April: default | time-ordered |
|---|---|---|---|---|---|---|
| user stance R², unseen period, prototype shares | 0.408 | 0.381 | 0.366 | 0.345 | 0.248 | 0.247 |
| the same from the belief | 0.521 | 0.492 | 0.384 | 0.348 | 0.393 | 0.383 |
| NMI of prototypes with topics | 0.053 | 0.044 | 0.179 | 0.149 | 0.128 | 0.118 |
| same-user minus other-user cosine of retweeted items, unseen period | 0.062 | 0.061 | 0.208 | 0.192 | 0.166 | 0.162 |
| day-ahead KL vs daily reversion | +15% | +13% | +4% | +4% | +6% | +9% |

- **Time-ordered halves** (`--ordered-halves`: the earlier half of a user's retweets against the later half, so that the two halves share a stance but not a topic; three seeds). The prototypes do carry less topic, but the stance readout is no better and on two corpora worse, and the separation of users on unseen days does not move. The topic a random split lets through is not posing as stance; it carries stance (each camp has its subjects).
- **A soft balance** (`--balance-strength`: unbalanced transport, so that prototypes may differ in size; 1 is Sinkhorn; one seed, five folds). Stance R² from the prototype shares, unseen period, on `uk_liz_truss`: 0.409 (1), 0.382 (0.9), 0.343 (0.7), 0.462 (0.5); on `ruwar`: 0.254, 0.215, 0.216, 0.248. At 0.5 one prototype holds 65% of the `uk_liz_truss` users (2.8 effective prototypes instead of 6.7) and the forecast is no better; nothing holds on both corpora.
- No two prototypes are closer than cosine 0.9 in any run: the "near-copies" of the Limits are alike in content, not in position.

## More baselines, and what the stance forecast owes to the encoder (2026-11-15)

**Day-ahead forecast of the composition against time-series baselines** (KL; fitted on each fold's training days, scored on the same test days; five folds, three seeds; computed from the dumped daily series):

| | `uk_liz_truss` | `russophobia` | `ruwar` from April |
|---|---|---|---|
| **BeliefWMv6** | **0.0075** | **0.0440** | **0.0114** |
| daily smoothing with reversion (a filter on days, blind to the number of users) | 0.0088 (+14%, 13 of 15) | 0.0446 (+1%, 10) | 0.0123 (+7%, 10) |
| daily reversion | 0.0088 (+15%) | 0.0457 (+4%) | 0.0122 (+6%) |
| exponential smoothing | 0.0106 (+29%) | 0.0520 (+15%) | 0.0134 (+15%) |
| VAR(1) with ridge | 0.0107 (+30%) | 0.0482 (+9%) | 0.0135 (+15%) |
| GRU on the last 7 days | 0.0130 (+42%) | 0.0533 (+17%) | 0.0153 (+25%) |
| mean of the last 7 days | 0.0125 (+40%) | 0.0598 (+26%) | 0.0160 (+29%) |
| persistence | 0.0106 (+29%) | 0.0618 (+29%) | 0.0157 (+27%) |
| training mean | 0.0147 (+49%) | 0.0614 (+28%) | 0.0168 (+32%) |

The model is first on every corpus. The models with more parameters (VAR, GRU) are well behind: a training period has 60 to 120 days.

**User stance from the retweet graph, without text** (`graph_embedding`: the spectral embedding of the training period's user-by-item, or user-by-author, retweet graph, 16 dimensions, largest connected piece, users with four retweets; the same ridge readout on the unseen period, on the users the graph holds). R² per fold, one seed:

| | BeliefWMv6, same users | graph by items | graph by authors | test users the graph holds |
|---|---|---|---|---|
| `uk_liz_truss` | 0.54, 0.39, 0.46, 0.26, 0.51 | 0.60, 0.36, 0.37, 0.15, 0.38 | 0.59, 0.37, 0.35, 0.16, 0.37 | 69% |
| `russophobia` | 0.60, 0.61, 0.41, 0.49, 0.40 | 0.12, −0.32, 0.38, −3.53, 0.25 | 0.26, 0.47, 0.41, 0.08, −0.02 | 33% |
| `ruwar` from April | 0.48, 0.57, 0.50, 0.52, 0.49 | 0.28, 0.26, 0.32, 0.19, 0.22 | 0.32, 0.31, 0.35, 0.25, 0.26 | 75% |

The encoder reads stance better than the graph in 13 of 15 folds, places the users and items the graph has never seen, and is steadier (the graph's readout breaks where it holds few users).

**The stance forecast does not need the encoder.** The best forecast of the LLM stance histogram is the filter of the histogram's own history (`population filter`), which never touches the encoder; splitting it by prototype and weighting by the forecast composition ties with it, for 8, 16 and 32 prototypes (day ahead, W1, one seed):

| | `uk_liz_truss` | `russophobia` | `ruwar` from April |
|---|---|---|---|
| population filter | 0.0809 | 0.1564 | 0.0508 |
| prototype filter × model, 8 / 16 / 32 prototypes | 0.0820 / 0.0828 / 0.0847 | 0.1535 / 0.1539 / 0.1543 | 0.0509 / 0.0508 / |
| prototype filter × the day's true composition, 16 prototypes | 0.0795 | 0.1384 | 0.0487 |

Two ways of making the encoder necessary were tried and failed:

- **No stance scores after the training period** (then the population filter cannot run; each prototype keeps its training histogram and the forecast composition mixes them). Against the training histogram: −4% (`uk_liz_truss`), +2% (`russophobia`), +2% (`ruwar`); with the day's true composition +2%, +15%, +1%.
- **Who speaks instead of what is said**: the target is the histogram of the speakers' usual stance (a user's mean stance on the training days, the day itself left out; 39% to 61% of a test day's speakers have one), each prototype has a fixed histogram of its people, so all change must come from the composition. Day ahead, W1, 16 prototypes:

| | `uk_liz_truss` | `russophobia` | `ruwar` from April |
|---|---|---|---|
| training histogram | 0.0556 | 0.0747 | 0.0189 |
| persistence | 0.0342 | 0.0913 | 0.0150 |
| filter of the target's own history | 0.0338 | 0.0706 | 0.0145 |
| prototypes' people × model forecast | 0.0553 | 0.0729 | 0.0202 |
| prototypes' people × the day's true composition | 0.0476 | 0.0593 | 0.0150 |

On `uk_liz_truss` and `ruwar` even the true composition does not beat persistence: the prototypes do not resolve the speakers' stance within a day's crowd. On `russophobia` the true composition is the best of all, but the forecast one is not better than the training histogram.

- **A longer time scale.** A day's histogram rests on about 70 effective tweets (64 to 143 over the corpora), so its floor, the error left when the day's tweets are redrawn, is high; over blocks of days the floor falls and the room between it and the better of persistence and the training histogram grows (second half of each corpus, events):

| block | `uk_liz_truss`: floor | room | `russophobia`: floor | room | `ruwar` from April: floor | room |
|---|---|---|---|---|---|---|
| 1 day | 0.058 | 35% | 0.072 | 37% | 0.039 | 27% |
| 3 days | 0.044 | 46% | 0.063 | 49% | 0.029 | 31% |
| 7 days | 0.034 | 49% | 0.056 | 54% | 0.022 | 37% |
| 14 days | 0.023 | 65% | 0.052 | 49% | 0.016 | 49% |

But the composition does not fill that room. With the fold-0 models and the whole second half as test, a stance state per prototype mixed by **the composition that came** against one state for the whole crowd (8 prototypes; 16 are alike):

| block | `uk_liz_truss` | `russophobia` | `ruwar` from April |
|---|---|---|---|
| 1 day | +1% | +13% | +2% |
| 2 days | +2% | +13% | +1% |
| 3 days | −8% | +12% | +2% |
| 7 days | −15% | +14% | 0% |
| 14 days | −12% | +9% | |

(few blocks at 7 and 14 days.) `russophobia` is also the corpus whose effective number of tweets does not grow with the block (64 a day, 107 a fortnight): the same few tweets dominate it for weeks.

**What this says.** A change of the crowd's stance has two parts: who speaks (the shares of the prototypes) and what the same people endorse (the stance inside a prototype). The model is built on the first: the person loss makes the belief invariant to what changes from day to day. On `uk_liz_truss` and `ruwar` the stance histogram moves almost only by the second part, at every time scale; on `russophobia` the first part carries about 13% of what a forecast can gain, and the model's forecast of the composition, 4% better than the daily reversion there, is not good enough to collect it. So the forecast of the composition and the forecast of the LLM stance are two problems, and only the first is the model's.

## Person losses without prototypes (2026-11-16)

The same two halves of a user's retweets, the same linear encoder, another loss (`beliefwm.v6.selfsup`, `scripts/run_belief_ssl.py`). The question: is it the split of a user's retweets that makes the beliefs carry stance, or the Sinkhorn prototypes?

| `--loss` | What it does | What keeps it from collapsing |
|---|---|---|
| `v6` | the person loss of BeliefWMv6, without the dynamics loss (reference) | Sinkhorn balance, slow encoder |
| `infonce` | the two halves of a user are a positive pair, the batch's other users the negatives | the negatives |
| `jepa` | a small predictor maps one half to the other as a slow copy of the encoder reads it (cosine error) | slow encoder and stop-gradient |
| `reg --reg rdmreg` | the two halves are pulled together directly (LeJEPA / LeVJEPA: no slow copy, no stop-gradient, no predictor), plus RDMReg on each half | the sparse non-negative target of Rectified LpJEPA |
| `reg --reg sigreg` | the same with SIGReg | the isotropic Gaussian target of LeJEPA |
| `pca` | the leading principal directions of the training items (reference: nothing learned from people) | |

A half's belief is the encoder's output averaged over its 16 items; with RDMReg it is rectified after the average (the mean of sixteen rectified items is almost never zero). The unit-length embeddings are multiplied by `sqrt(1024)` before the encoder: without it a linear map cannot reach the unit variance both regularisers ask for within the training steps, and the regulariser stays unmet.

No prototypes are fitted, so every score is read from the beliefs: `user stance R²` as above from the mean belief, `halves` the cosine of two halves of a user against halves of two users, `topic share` the share of the items' belief variance between the 30 topic clusters, `directions in use` the effective rank of the users' beliefs.

```bash
uv run python scripts/run_belief_ssl.py --fold 0 --loss reg --reg rdmreg --reg-weight 0.1
uv run python scripts/run_belief_ssl.py --fold 0 --loss infonce --temperature 0.05
scripts/run_belief_ssl_queue.sh jobs.txt             # lines of "<tag> <arguments>", one run per GPU
uv run python scripts/tabulate_belief_ssl.py uk_      # pools outputs/ssl/logs/<tag>_f<fold>_s<seed>.json
```

**Everything below is one seed** (seed 0) over the five folds; the runs on three corpora with three seeds were stopped before they finished.

### 16 dimensions

| | `uk_liz_truss`: stance R² seen | unseen | halves: same user / two users | topic share | directions in use (of 16) | `russophobia`: stance R² unseen |
|---|---|---|---|---|---|---|
| v6 person loss | 0.689 | 0.533 | 0.82 / 0.60 | 0.28 | 4.6 | 0.387 |
| invariance + RDMReg, weight 0.1 | 0.695 | 0.521 | 0.98 / 0.85 | 0.28 | 3.2 | 0.404 |
| JEPA | 0.645 | 0.496 | 0.98 / 0.92 | 0.44 | 3.3 | 0.406 |
| InfoNCE, temperature 0.05 | 0.699 | 0.488 | 0.83 / 0.66 | 0.11 | 12.3 | 0.446 |
| PCA | 0.507 | 0.477 | 0.62 / 0.53 | 0.52 | 12.9 | 0.253 |
| invariance + SIGReg, weight 0.1 | 0.541 | 0.445 | 0.23 / 0.00 | 0.22 | 15.9 | |

- **Every loss trains without collapse, and none is clearly better than the v6 person loss.** On `uk_liz_truss` the order is v6, RDMReg, JEPA, InfoNCE, PCA, SIGReg within 0.09; on `russophobia` InfoNCE is first and v6 last of the learned ones, and all are far above PCA. With one seed these orders are not established.
- **RDMReg works best when it is not met.** At weight 0.1 about 70% of the coordinates are zero and three directions are in use; the regulariser only keeps the beliefs from collapsing to a point. At weight 1, nearer its target, the unseen R² falls (0.48), and below 0.1 it falls faster (0.43 at 0.07, 0.38 at 0.05). Laplace and Gaussian targets (`--shape 1`, `2`) are alike (0.521, 0.524).
- **SIGReg fills all 16 directions** and the two halves of a user then agree little (cosine 0.2 to 0.4): most of the directions it forces open carry nothing stable about the person. Fewer dimensions do not help (0.12 with 4, 0.36 with 8).

### Tuning InfoNCE and RDMReg (`uk_liz_truss`)

One factor at a time from the two rows above (44 settings). Within 0.01 of the base: weight decay (1e-2, 1e-1), 4,096 users per batch, 2,000 or 12,000 steps, and for InfoNCE the temperature (0.02 to 0.1) and the learning rate. Worse: an MLP encoder (InfoNCE 0.31, RDMReg 0.38, with the seen-period score unchanged: it overfits), 8 or 32 items per half, RDMReg with learning rate 3e-3 (0.44) or a sparser target (`--mean-shift -1`: 0.48). A projector between the belief and the loss helps InfoNCE a little (0.50 to 0.51). Only the width of the belief moves the score:

| belief width | PCA | v6 person loss | InfoNCE | RDMReg (best weight) |
|---|---|---|---|---|
| 16 | 0.477 | 0.533 | 0.488 | 0.521 |
| 32 | 0.563 | 0.557 | 0.512 | 0.542 |
| 64 | 0.622 | 0.605 | 0.538 (0.568 with a projector) | 0.554 (0.611 with a projector) |
| 128 | 0.652 | 0.629 | 0.570 | 0.571 |
| 256 | 0.657 | | 0.602 | 0.591 |

- **At equal width PCA is as good as or better than every learned encoder from 32 dimensions on.** The person losses are ahead of it only at 16. A ridge readout of the LLM stance from the beliefs rewards how much of the text embedding is kept, and the stance is linearly readable from the text; a person loss throws information away. This score cannot rank these losses.
- RDMReg gains little from width because it uses 3 to 6 directions at any width; with a projector the belief is no longer under the sparse constraint (26 directions in use at 64) and it reaches v6 and PCA.
- What the person losses do change is elsewhere: the share of topic in the beliefs (PCA 0.52 at 16 dimensions, InfoNCE 0.11) and how alike the two halves of a user are.

**What this leaves open.** All of these losses encode one relation, that a person agrees with themselves, against random other users as negatives, and are scored by one proxy. Which analyses the representation is for (who approves of what, how a group answers a proposition, how groups move, who influences whom) should fix what must be near in the space and which pairs a loss contrasts; that, and data with explicit agreement and disagreement (Polis, Community Notes), is taken up in a new repository.

## BeliefWMv1 on the same data (`--baseline v1`)

BeliefWMv1 with its own losses and recipe (sliced Wasserstein prediction, RDMReg, user consistency; 60 epochs), given the same frozen embeddings, a linear encoder (with v1's non-negative output) and the same 3-hour windows. v1 has no prototypes; eight are fitted by k-means on its training beliefs so that the same scores apply. Five folds, three seeds.

| | stance R² seen | unseen | NMI with topics | stance inside topics |
|---|---|---|---|---|
| `uk_liz_truss`: v6 | 0.658 | 0.408 | 0.053 | 0.079 |
| `uk_liz_truss`: v1 | 0.288 | 0.218 | 0.338 | 0.011 |
| `russophobia`: v6 | 0.541 | 0.366 | 0.179 | 0.057 |
| `russophobia`: v1 | 0.209 | 0.150 | 0.329 | 0.009 |

v1's prototypes are topics, close to the PCA baseline. Read from v1's 16 belief coordinates instead of the prototypes, the user stance R² is 0.43 / 0.39 (`uk_liz_truss`) and 0.37 / 0.24 (`russophobia`): its space holds some stance, but not in a form that can be named.

Day-ahead KL on v1's prototypes (another space than v6's, so compare each row with its baselines):

| | v1's own predictor | persistence | daily reversion | v6 predictor on v1's beliefs |
|---|---|---|---|---|
| `uk_liz_truss` | 0.0558 | 0.0419 | 0.0378 | 0.0337 |
| `russophobia` | 0.0518 | 0.0559 | 0.0424 | 0.0422 |

v1's predictor, which pushes the crowd of users forward, is worse than repeating today on `uk_liz_truss` and worse than the daily reversion on both. The v6 predictor on the same representation beats every baseline on `uk_liz_truss` and ties the daily reversion on `russophobia`.

## Limits

- **The dynamics are simple**: one decay rate and a filter. Every richer structure tried above failed out of sample. The model forecasts how a shock fades, not which shock comes.
- **Nothing conditions the dynamics inside the model.** The news of the target day improves the day-ahead forecast by 2.6% (`uk_liz_truss`) and 1.2% (`russophobia`) with the GDELT feeds and not with the smaller ones; earlier news does not help at all.
- **The forecast is of who speaks, not of how negative the day is**: a fixed readout from the composition to the LLM stance does not hold over time (on `uk_liz_truss` it explains 46% of the day's mean stance before the mini-budget and is worse than nothing after). The stance histogram can be forecast better than its baselines only with a filtered stance state, and that state works as well without the prototypes.
- **Four of the eight prototypes are near-copies** of the majority camp (the balance constraint).
- Three corpora, one language model's embeddings. The sweeps of K and of the belief dimension have one seed.
- **Read from the beliefs, the user stance does not need the person loss beyond 16 dimensions**: PCA of the text embeddings reads it as well at 32 and better from 64 (see "Person losses without prototypes"). The advantage of the model over text alone in the tables above is in the prototypes.
