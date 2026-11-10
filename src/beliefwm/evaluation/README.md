# `beliefwm.evaluation` — scoring forecasters out of sample

How well does a forecaster predict the [population series](../population/README.md) on windows it was not fitted on? This package fits the [classical baselines](../baselines/README.md) and the world model fold by fold, scores them one step ahead and in free runs, and turns the world model's crowds into the composition and histogram forecasts the scores need.

```
evaluation/
├── folds.py        expanding-window folds, free-run origins
├── metrics.py      composition W1, histogram W1 and MMD, class and net-stance MSE
├── forecaster.py   Forecaster: what a scored model must provide
├── harness.py      evaluate_model: fit every fold, score one step and free runs
├── report.py       scores as JSON and as a table
├── readout.py      ridge readouts; forward chains that choose their strength
├── reversion.py    the reversion base, and ReversionBaseline (the base alone)
├── transport.py    stance map and the drift-moved histogram forecast
├── crowds.py       a trained model applied to every window: crowds, states, pushes
├── world_model.py  BeliefWMv1 as a forecaster, its control, per-fold training cache
└── participation.py  who shows up: per-class counts, news arms, BeliefWMv2, BeliefWMv3, BeliefWMv4
```

The command-line entry points are [`scripts/evaluate_belief_wm_v1.py`](../../../scripts/evaluate_belief_wm_v1.py) (compositions and histograms) and [`scripts/evaluate_belief_wm_v2.py`](../../../scripts/evaluate_belief_wm_v2.py), [`evaluate_belief_wm_v3.py`](../../../scripts/evaluate_belief_wm_v3.py) and [`evaluate_belief_wm_v4.py`](../../../scripts/evaluate_belief_wm_v4.py) (who shows up, with and without news).

## The protocol

- **Folds.** The first half of the steps is the first training block; the rest is split into five test blocks, and fold `k` trains on everything before its block (texasgun: 147, 176, 206, 235, 265 training steps). Time order is never broken.
- **One step.** Every test window is forecast from the observed window before it.
- **Free run.** From up to 40 origins spread over each test block, the forecaster sees the origin once and feeds its own forecasts back for up to 24 windows; a run stops where the series has a gap. One-step scoring hands the truth back at every window and flatters anything with inertia; a free run makes the dynamics show themselves.
- **Metrics**, per window: composition W1 (in class widths: misplacing mass one class over costs half as much as across the scale), histogram W1 (in stance units on `[-1, 1]`), histogram MMD (Gaussian kernel, bandwidth 0.25), the Dirichlet-multinomial log-likelihood of the class counts, and, for reference, class MSE and net-stance MSE. Pooled numbers average over every scored window of every fold; per-fold numbers are kept to show whether an advantage is steady.
- **AIC and BIC** come from one more fit on all steps.

Each fold is fitted once and serves both kinds of scoring.

## The world model as a forecaster

The world model predicts a cloud of beliefs, not a composition. Two readouts translate, both refitted per fold on training windows only, with every choice (ridge strength, reversion member, transport knobs) made on **forward chains** inside the training steps — fit on a prefix, validate on the slice after it — never on a test window:

- **Composition** = the **reversion base** (shares relax toward an attractor; one of three estimators, chosen on the chains) **plus a ridge correction** of its log-ratio coordinates, read off the pushed crowd's per-dimension mean and variance. "No correction" is on the menu, and the chains often pick it.
- **Histogram**: a ridge **stance map** sends each user's belief to a stance. Each observed user of the source window moves by the stance change the predictor's drift implies for their belief, shrunk by a factor chosen on the chains (0 = not moved), and the moved histogram is blended toward the training histogram (people leaving and arriving).

Every fold trains a **new model from scratch** on its training steps — a belief space that had seen its test windows would win by leakage. Stance scores never reach the encoder or the predictor. Trained models are cached on disk by configuration, training steps and data, so re-scoring never retrains.

Three forecasters separate what the world model adds:

| Forecaster | Composition | Histogram |
|---|---|---|
| `reversion-base` | the reversion base alone | observed histogram, renewed |
| `readout-current` | base + correction read off the crowd **before** the push (frozen in a free run) | observed histogram, renewed |
| `belief-wm-v1` | base + correction read off the **pushed** crowd | observed users moved by the drift, renewed |

The gap from `reversion-base` to `readout-current` is what the belief space adds; the gap from `readout-current` to `belief-wm-v1` is what pushing adds.

## Usage

```bash
uv run python scripts/evaluate_belief_wm_v1.py --dataset texasgun \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation/texasgun
```

Trains 6 models per seed (five folds and all steps; about 1.5 minutes each on an RTX A5000), scores the four baselines, `reversion-base`, `readout-current` and `belief-wm-v1`, logs a table per seed and writes `report.json`. Options: `--window`, `--min-users`, `--since` (the windows), `--belief-dim`, `--prediction-slices`, `--epochs`, `--stride-mix` (the training recipe), `--folds`, `--horizon`, `--max-origins` (the scoring).

From Python:

```python
from beliefwm.baselines.noisy_voter import NoisyVoterBaseline
from beliefwm.data.catalog import get_dataset
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.evaluation.harness import evaluate_model
from beliefwm.evaluation.report import score_table
from beliefwm.evaluation.world_model import TrainedModels, WorldModelForecaster, WorldModelRuns
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.population.load import load_post_stances, load_series
from beliefwm.train.config import TrainConfig
from beliefwm.train.windows import WindowIndex

spec = get_dataset("texasgun")
series = load_series(spec, "3h")
index = WindowIndex.from_store(EmbeddingStore.load(spec.embeddings_dir()), "3h")
source = TrainedModels(index, BeliefWMv1Config(), TrainConfig(device="cuda:1"))
runs = WorldModelRuns(source, index, series, load_post_stances(spec))
scores = [
    evaluate_model(model, series) for model in (NoisyVoterBaseline(), WorldModelForecaster(runs))
]
print(score_table(scores))
```

The window index must cut the same windows as the series (the runs check this): a dataset that needs a date filter gets the same `since` in `load_series`, `load_post_stances` and `WindowIndex.from_store`. ruwar, with its own recipe (24-dimensional beliefs, 384 slices, stride 1 only):

```bash
uv run python scripts/evaluate_belief_wm_v1.py --dataset ruwar --window 6h \
    --since 2022-01-01 --belief-dim 24 --prediction-slices 384 --stride-mix 1 \
    --seeds 0 --device cuda:1 --out outputs/evaluation/ruwar
```

## Checked against the old code

- **The harness.** The four baselines scored by the new harness and by the old one on texasgun (3 h), ruwar (6 h, since 2022-01-01) and ukpolitics (1 day): every pooled and per-fold one-step number, every free-run curve, AIC and BIC — 6,420 numbers, bit for bit.
- **The readouts**, on the six models the old code trained for texasgun seed 0 (loaded into `BeliefWMv1`), against the old code run on the same six:
  - `readout-current`: every forecast array and every score bit for bit.
  - `belief-wm-v1`: one-step scores agree to 2e-9 and histogram forecasts bit for bit. Free runs differ in fold 2, the only fold whose correction was kept: the linear field now pulls toward the crowd's **weighted** mean, and a free-running crowd carries unequal weights (see the top-level README). With the old unweighted mean patched back in, every array matches bit for bit. The change moves the mean free-run composition W1 from 0.1831 to 0.1869.
  - `reversion-base` scores the same as `readout-current` on these models: in every fold the chains dropped the correction.

## texasgun, trained by the new code

Three seeds (`outputs/evaluation/texasgun`), every model trained by the new `train` package. One step: composition W1, histogram W1 and MMD, log-likelihood per window; free run: composition W1 averaged over the 24 leads.

| Forecaster | class W1 | density W1 | density MMD | LL / window | free-run class W1 |
|---|---|---|---|---|---|
| constant | 0.2066 | 0.1440 | 0.1979 | −11.893 | 0.2012 |
| persistence | 0.1093 | 0.0776 | 0.1146 | −10.726 | 0.2460 |
| arima | 0.1075 | 0.1024 | 0.1453 | −10.645 | 0.1883 |
| noisy-voter | 0.1112 | 0.0802 | 0.1129 | −10.687 | 0.1922 |
| reversion-base | 0.1084 | 0.0757 | 0.1088 | −10.673 | 0.1876 |
| readout-current (seeds 0 / 1 / 2) | 0.1095 / 0.1205 / 0.1080 | 0.0757 | 0.1088 | −10.706 / −10.975 / −10.672 | 0.1980 / 0.2418 / 0.1813 |
| belief-wm-v1 (seeds 0 / 1 / 2) | 0.1097 / 0.1087 / 0.1080 | 0.0757 | 0.1088 | −10.708 / −10.698 / −10.670 | 0.1868 / 0.1836 / 0.1838 |
| old learned (seeds 0 / 1 / 2) | 0.1087 / 0.1097 / 0.1083 | 0.0757 | 0.1088 | −10.691 / −10.755 / −10.678 | 0.1831 / 0.1844 / 0.1834 |

The new models land where the old ones did. Read honestly, the table says the world model adds little beyond its own readout's base: in the fit on all steps every seed keeps no correction and does not move the histogram (shift scale 0), so `belief-wm-v1` scores within a few thousandths of `reversion-base`, ahead of it only in free runs (0.184–0.187 against 0.188), and its histogram scores are exactly the base's. `readout-current` shows the risk of a correction read off the unpushed crowd: in seed 1 the chains kept one that hurt badly on the test blocks.

## ruwar, trained by the new code

Seed 0 (`outputs/evaluation/ruwar`; 6-hour windows from 2022-01-01, 24-dimensional beliefs, 384 slices, stride 1; about 3 hours on an RTX A5000 for the six models):

| Forecaster | class W1 | density W1 | density MMD | LL / window | free-run class W1 |
|---|---|---|---|---|---|
| constant | 0.0889 | 0.0753 | 0.1095 | −12.821 | 0.0885 |
| persistence | 0.0711 | 0.0595 | 0.0880 | −12.343 | 0.1178 |
| arima | 0.0641 | 0.0572 | 0.0860 | −12.181 | 0.0876 |
| noisy-voter | 0.0646 | 0.0542 | 0.0803 | −12.152 | 0.0875 |
| reversion-base | 0.0639 | 0.0540 | 0.0798 | −12.155 | 0.0859 |
| readout-current | 0.0639 | 0.0540 | 0.0798 | −12.155 | 0.0859 |
| belief-wm-v1 | 0.0639 | 0.0540 | 0.0798 | −12.155 | 0.0859 |

The old ruwar run (`ruwar-d24v3`) reported a one-step class RMSE of 0.05205, −12.155 per window and a free-run class MSE of 4.765e-3; the new run gives the same three numbers. Here the world model adds nothing at all: in every fold the chains drop the correction and the histogram is not moved, so both world-model forecasters are exactly `reversion-base` — which is why the old run's three seeds were identical, and why more seeds are not worth the GPU time.

## Who shows up: BeliefWMv2 and the news

Every score above is told how many people the next window has and predicts only how they split — which hides the news, whose effect is on how many people post. `participation.py` scores an **unbalanced** forecast instead: the next window's log active users and its composition, combined into per-class counts `n_c = N · s_c`, scored by the squared error of `log(1 + n_c)` averaged over the classes, on the same five expanding folds.

Every forecaster runs in three **arms**: `none` (no news), `reaction` (the real news actions, see [`news`](../news/README.md)) and `placebo` (the same actions shifted by half the series). In every fold of a news arm the news gate, fitted on that fold's training steps only, decides whether the news may act; when it closes, the actions are replaced by their training mean — for the world model before training, so the news cannot shape any weight.

| Forecaster | Volume | Composition |
|---|---|---|
| `persistence` | this window's counts | |
| `volume-head` | the closed-form gated volume head | the reversion base |
| `belief-wm-v2` | log users + BeliefWMv2's mass head | the BeliefWMv1 readout on BeliefWMv2's crowds |

`volume-head` is news without a world model; `belief-wm-v2` against it is what the world model adds to the volume; `reaction` against `none` is what the news adds; `placebo` shows whether it needs the right days.

```bash
uv run python scripts/evaluate_belief_wm_v2.py --dataset ukpolitics --feed coling \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v2/ukpolitics
```

Defaults: daily windows, the recipe of BeliefWMv1 (16-dimensional beliefs, 256 slices) at stride 1, mass weight 1. Options: `--feed`, `--arms`, `--placebo-shift`, `--window`, `--since`, `--min-users`, `--belief-dim`, `--prediction-slices`, `--mass-weight`, `--epochs`, `--stride-mix`, `--folds`. Writes `report.json` (pooled and per-fold errors, the gate's decision per fold) and logs a table per seed.

### Results, trained by the new code

Daily windows, defaults, three seeds (0, 1, 2), GPU. Held-out `log(1 + n_c)` MSE; `belief-wm-v2` is the mean of the three seeds, and "old" is the old code's mean on the same datasets. Gate: one sign per fold, `+` open, `0` closed.

| Dataset (feed) | persistence | volume-head none | volume-head reaction | gate | v2 none | v2 reaction | v2 placebo | old none | old reaction | old placebo |
|---|---|---|---|---|---|---|---|---|---|---|
| ukpolitics (coling) | 0.0766 | 0.0655 | 0.0569 | `+++++` | 0.0641 | **0.0524** | 0.0641 | 0.0639 | 0.0514 | 0.0635 |
| ukpolitics2019 (gdelt_share) | 0.0559 | 0.0435 | 0.0424 | `+++++` | 0.0423 | **0.0404** | 0.0422 | 0.0422 | 0.0404 | 0.0422 |
| uk_liz_truss (coling) | 0.0677 | 0.0713 | **0.0628** | `0++++` | 0.0719 | 0.0651 | 0.0721 | 0.0719 | 0.0652 | 0.0721 |
| russophobia (coling) | 0.1939 | **0.1641** | 0.1641 | `00000` | 0.1671 | 0.1674 | 0.1672 | 0.1670 | 0.1682 | 0.1683 |
| unitedkingdom (coling) | 0.0720 | **0.0503** | 0.0505 | `++0+0` | 0.0607 | 0.0606 | 0.0606 | 0.0607 | 0.0611 | 0.0606 |

The placebo's gate closed in every fold of every dataset. Seed spread of `belief-wm-v2` is at most 0.006 (uk_liz_truss), smaller elsewhere.

- **The new code reproduces the old one**: every `none` score within 0.0003 of the old, every `reaction` score within 0.001, every placebo within 0.0006 except russophobia (0.0011, where the shift differs, see below). Bold: the best forecaster of each dataset.
- **The news helps where its gate opens**: `reaction` beats `none` by 18% on r/ukpolitics, 4% on r/ukpolitics 2019 and 9.5% on uk_liz_truss, and the placebo does not.
- **The world model adds little on top**: `belief-wm-v2 reaction` beats the closed-form `volume-head reaction` on r/ukpolitics (0.0524 against 0.0569) and r/ukpolitics 2019, but loses on uk_liz_truss, and loses clearly on russophobia and r/unitedkingdom, where the closed-form head with the reversion base is the best forecaster.
- russophobia `reaction` differs from `none` although its gate never opened: the silenced action still widens the mass head, which changes the initial weights drawn from the seed.
- The old runs used placebo shifts of 55 (uk_liz_truss) and 80 (russophobia) windows; here every placebo is shifted by half the series (83 and 158).

### Checked against the old code

- The news windows, actions, placebo, gate coefficients and silenced actions: see [`news`](../news/README.md) (72 arrays, bit for bit).
- Training: see [`model`](../model/README.md) (bit for bit with the old per-window evaluation of the mass head).
- **Forecasting**, on the 30 checkpoints the old code trained for r/ukpolitics (arms `none` and `reaction`, five folds, three seeds), loaded into BeliefWMv2: every crowd state agrees to 5e-6 and every volume forecast to 2e-7 (float32 rounding: the states are summed in a different order), and the gate's decision is the same in every fold.
- `persistence` reproduces the old 0.07658 on r/ukpolitics.
- Not comparable bit for bit: the composition. The old runs used a different readout (`residual_cloud`); here it is the BeliefWMv1 readout of this package. And the old `reaction` arm also let the news move the crowd inside the push, which had no measurable effect and is not carried over.

## BeliefWMv3 and BeliefWMv4

The same unbalanced scoring, folds and arms as BeliefWMv2. Both models give every author of the source window a weight (see [`model`](../model/README.md)); `reweighted_model_counts` sums the weights into the volume and each author's weight into the class of their observed stance for the composition. The news is both days' (`paired_actions`) behind the same gate (`PairedNewsGate`), silenced before training when the gate closes.

```bash
uv run python scripts/evaluate_belief_wm_v3.py --dataset ukpolitics --feed coling \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v3/ukpolitics
uv run python scripts/evaluate_belief_wm_v4.py --dataset ukpolitics --feed coling \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v4_cells2/ukpolitics
uv run python scripts/evaluate_belief_wm_v4.py --dataset ruwar --window 6h --since 2022-01-01 \
    --belief-dim 24 --prediction-slices 384 --arms none --seeds 0 --device cuda:1 \
    --out outputs/evaluation_v4_cells2/ruwar
```

ruwar has no news feed and runs with `--arms none` only. The v4 script adds `--prototypes` and `--cells-per-user`.

### Results

Daily windows (ruwar: 6 hours from 2022-01-01, its own recipe, seed 0 only), defaults, means of seeds 0, 1 and 2; the seeds agree to within 0.003 (BeliefWMv4 on russophobia) and mostly to within 0.0007. Each cell is total `log(1 + n_c)` MSE / volume MSE / composition MSE. The arm shown is `reaction` where the gate opens (r/ukpolitics `+++++`, r/ukpolitics 2019 `+++++`, uk_liz_truss `0++++`, r/unitedkingdom `++0+0`) and `none` where it never does (russophobia) or there is no news (ruwar). Persistence's volume and composition MSE are 0.0621 / 0.00171, 0.0469 / 0.00104, 0.0485 / 0.00210, 0.1094 / 0.01172, 0.0576 / 0.00179 and 0.0591 / 0.00323 in table order.

| Dataset | persistence | volume-head | v2 | v3 | v4 |
|---|---|---|---|---|---|
| ukpolitics | 0.0766 | 0.0569 / 0.0422 / 0.00168 | **0.0523** / 0.0367 / 0.00170 | 0.0531 / 0.0381 / 0.00171 | 0.0560 / 0.0412 / 0.00169 |
| ukpolitics2019 | 0.0559 | 0.0424 / 0.0351 / 0.00086 | 0.0404 / 0.0330 / 0.00086 | **0.0388** / 0.0296 / 0.00104 | 0.0442 / 0.0352 / 0.00103 |
| uk_liz_truss | 0.0677 | 0.0628 / 0.0407 / 0.00232 | 0.0651 / 0.0424 / 0.00232 | **0.0612** / 0.0421 / 0.00211 | 0.0639 / 0.0449 / 0.00210 |
| russophobia | 0.1939 | **0.1641** / 0.1032 / 0.00842 | 0.1671 / 0.1030 / 0.00844 | 0.1895 / 0.1040 / 0.01171 | 0.1781 / 0.0983 / 0.01081 |
| unitedkingdom | 0.0720 | **0.0505** / 0.0364 / 0.00169 | 0.0606 / 0.0460 / 0.00168 | 0.0611 / 0.0465 / 0.00178 | 0.0622 / 0.0477 / 0.00178 |
| ruwar | 0.1019 | **0.0607** / 0.0250 / 0.00271 | — | 0.0663 / 0.0211 / 0.00325 | 0.0668 / 0.0236 / 0.00320 |

`none` against `reaction`, total MSE:

| Dataset | v3 none → reaction | v4 none → reaction |
|---|---|---|
| ukpolitics | 0.0625 → 0.0531 (−15%) | 0.0640 → 0.0560 (−12%) |
| ukpolitics2019 | 0.0417 → 0.0388 (−7%) | 0.0447 → 0.0442 (−1%) |
| uk_liz_truss | 0.0686 → 0.0612 (−11%) | 0.0676 → 0.0639 (−5.5%) |

The placebo's gate closed in every fold, and its scores are those of `none`.

- **Volume.** BeliefWMv3 has the best volume of all forecasters on r/ukpolitics 2019 and ruwar; BeliefWMv4 has it on russophobia (0.0983), where the earlier BeliefWMv3 with the crowd's state as input overfitted. On r/unitedkingdom every world model loses the volume to the closed-form head (0.046–0.048 against 0.036); why is not known.
- **The news.** It helps BeliefWMv3 more than BeliefWMv4. In BeliefWMv4 the news enters a linear equation without multiplying the prototype's position, so it moves every kind's count by the same factor: it can change how many come but not who.
- **The composition.** BeliefWMv3's is persistence's on every dataset; BeliefWMv4's is persistence's except on russophobia (0.0108 against 0.0117). Both beat the reversion base on uk_liz_truss and lose to it elsewhere. The reversion base is fitted on the stance shares themselves, which the world models never see in training.

### What limits BeliefWMv4's composition

Two checks on frozen models:

- **k-means cells on BeliefWMv3's beliefs.** The trained encoder of every fold, frozen; k-means on the training authors (K = 8 to 128); every author to the nearest cell; one linear equation for every cell's change of log count, fitted by least squares. Composition MSE on russophobia falls with K, from 0.0113 (K = 8) to 0.0099 (K = 32) and 0.0090 (K = 128), against 0.0084 for the reversion base; on ruwar from 0.00314 to 0.00283 (persistence 0.00323, reversion base 0.00271); on the four other datasets it stays within a few percent of persistence. Pooling each cell's class mix over the training windows instead of today's is worse.
- **Each cell's usual size.** On the trained BeliefWMv4 models (arm `none`, five folds, seed 0), the count equation refitted by least squares in three forms: v4's own (shared, reading the prototype's position), plus a bias of its own for every cell, and with a bias and a pull of its own for every cell. Composition MSE: 0.00982, 0.00981 and 0.0102 on russophobia (v4 as trained: 0.0108), 0.00167, 0.00166 and 0.00167 on r/ukpolitics (v4: 0.00169). Giving every cell its own usual size changes nothing.

So with these cells no count equation does better than about 0.0098 on russophobia. The cells do not separate the stances well: weighting each cell by its authors, the largest class holds about 41% of a cell, where 35% would be chance.

### Running on a busy machine

The scripts read the embeddings into memory (`EmbeddingStore.load(..., mmap=False)`): training revisits every window each epoch, and on a machine whose page cache is churned by other jobs a memory map is read from disk again and again. When the machine is short of free pages, first touching fresh memory can also stall for seconds; glibc's `MALLOC_MMAP_THRESHOLD_=4294967296 MALLOC_TRIM_THRESHOLD_=68719476736 MALLOC_TOP_PAD_=1073741824` keeps freed memory in the heap for reuse and brought a BeliefWMv4 model from 15–28 minutes back to about one. `outputs/evaluation_v4_cells2/run_all.sh` runs every dataset this way, on GPU 1 only (`CUDA_VISIBLE_DEVICES=1`).

## Not here

The belief-space diagnostics and pass/fail gates of the old report (dead dimensions, effective rank, split-half reliability, linear probes), the `embedding-ridge` control, the readout variants the final recipe did not use, and the figures.
