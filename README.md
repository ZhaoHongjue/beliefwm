# beliefwm

A **belief world model** for social-media populations. Each post's sentence embedding is encoded into a small, non-negative *belief vector*; the authors active in a time window form a *crowd* — a cloud of belief points — and a predictor pushes that crowd forward one window at a time by **drift**, **diffusion** and **turnover** (people leaving and new people arriving). Training compares the pushed crowd with the crowd that actually came, using no stance labels at all.

This repository is a clean rebuild of an earlier research codebase, carried over one package at a time. Every carried-over package was checked against the old code on real data (see each package's README for what was compared and how).

## Status

| Package | What it does | State |
|---|---|---|
| [`data`](src/beliefwm/data/README.md) | The datasets: where they live, how they were built, how to read them | done |
| [`labeling`](src/beliefwm/labeling/README.md) | LLM stance scores for posts, hand-labelled gold sets, the LLM news-reaction prior | done |
| [`module`](src/beliefwm/module/README.md) | The networks: belief encoder, crowd, velocity field, density predictor, mass head, reweighting and prototype predictors | done |
| [`loss`](src/beliefwm/loss/README.md) | The training losses: prediction, anti-collapse, user consistency | done |
| [`model`](src/beliefwm/model/README.md) | `BeliefWMv1`: encoder + predictor + losses; `BeliefWMv2`: plus a mass head that can read news; `BeliefWMv3`: a reweighting predictor that reads news; `BeliefWMv4`: counts on learned prototypes | v3 and v4 evaluated |
| [`train`](src/beliefwm/train/README.md) | Windows, the training loop, saving models | done |
| [`population`](src/beliefwm/population/README.md) | The forecasting target: each window's stance composition and histogram, from the LLM scores | done |
| [`baselines`](src/beliefwm/baselines/README.md) | Classical forecasters: constant, persistence, ARIMA, noisy voter | done |
| [`evaluation`](src/beliefwm/evaluation/README.md) | Folds, forecast metrics, the world model's readouts; the world model against the baselines | done |
| [`news`](src/beliefwm/news/README.md) | News as an action on who shows up: windowed LLM reactions, the volume head, the news gate | done |
| [`reactions`](src/beliefwm/reactions/README.md) | Beliefs from reactions: reaction tables, the belief map (v5) and its measurements | done |
| [`v6`](src/beliefwm/v6/README.md) | `BeliefWMv6`: stance prototypes learned from who retweets what, and a predictor of their shares over 3-hour windows; prototype-free person losses (contrastive, JEPA, RDMReg, SIGReg) for comparison | evaluated on uk_liz_truss, russophobia and ruwar |

## How the pieces fit

```
datasets/<name>/                     data            labeling
  processed/<stem>.jsonl  ── posts ─────────────────▶ LLM stance scores (evaluation only)
  embeddings/<stem>/      ── sentence embeddings
        │
        ▼                            train.windows
  3-hour windows, consecutive pairs (source window t, target window t+k)
        │
        ▼                            model.BeliefWMv1  (= module + loss)
  encoder ─▶ one belief per author ─▶ crowd ─▶ predictor (k pushes) ─▶ predicted crowd
                                                                      │
                     losses: prediction (vs. the target crowd) + anti-collapse + user consistency
        │
        ▼                            train.trainer
  AdamW, cosine schedule, stride mix ─▶ outputs/<run>/model.pt
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync                  # the base environment
uv sync --extra vllm     # also vLLM, needed only to score posts or news with an LLM
```

vLLM 0.32 pins `torch==2.13`, `transformers<5.20` and `numpy<2.5`, so the whole project follows those versions.

### Datasets

`datasets/` is not in git (apart from the small GDELT downloads in `datasets/gdelt/raw/`). On the original machine each dataset is a symlink into shared storage. On a new machine, put each dataset folder at `datasets/<name>/` with the layout described in [`data`](src/beliefwm/data/README.md); `src/beliefwm/data/catalog.py` lists the seven datasets, their files and the recipe each was built with.

| Dataset | Platform | Use |
|---|---|---|
| `texasgun` | Twitter (INCAS), 2022-05 to 06 | development: where the model is tuned |
| `ruwar` | Twitter (INCAS), 2022-02 to 2023-04 | confirmation: the frozen recipe is checked here |
| `uk_liz_truss`, `ukpolitics`, `ukpolitics2019` | Twitter / Reddit, UK politics | news experiments where news helps |
| `russophobia`, `unitedkingdom` | Twitter / Reddit | negative controls for news |

## Training a model

Train `BeliefWMv1` with the texasgun recipe (16-dimensional beliefs, 60 epochs, stride mix 8/8/8/1) on the first half of texasgun's steps, on GPU 1:

```bash
uv run python scripts/train_belief_wm_v1.py \
    --dataset texasgun --train-fraction 0.5 \
    --device cuda:1 --out outputs/belief_wm_v1/texasgun-fold0-seed0
```

This takes under two minutes on an RTX A5000 and writes `model.pt` (configuration and parameters) and `training.json` (settings and per-epoch losses). Options: `--window`, `--min-users`, `--belief-dim`, `--epochs`, `--stride-mix`, `--seed`. Load the model back with:

```python
from pathlib import Path
from beliefwm.train.saving import load_model

model = load_model(Path("outputs/belief_wm_v1/texasgun-fold0-seed0/model.pt"))
```

The same thing from Python, with every step visible:

```python
from beliefwm.data.catalog import get_dataset
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.model.config import BeliefWMv1Config
from beliefwm.train.config import TrainConfig
from beliefwm.train.trainer import train
from beliefwm.train.windows import WindowIndex

store = EmbeddingStore.load(get_dataset("texasgun").embeddings_dir())
index = WindowIndex.from_store(store, "3h")  # 296 windows, 295 steps
steps = index.steps()
result = train(BeliefWMv1Config(), index, steps[: steps.size // 2], TrainConfig(device="cuda:1"))
print(result.history[-1])  # final epoch's mean losses
```

## Evaluating a model

Score `BeliefWMv1` against the baselines on texasgun with three seeds; every fold trains a new model (cached under `--out`), about 30 minutes on GPU 1:

```bash
uv run python scripts/evaluate_belief_wm_v1.py --dataset texasgun \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation/texasgun
```

Score `BeliefWMv2` and the news (who shows up, by class, with and without news) on r/ukpolitics:

```bash
uv run python scripts/evaluate_belief_wm_v2.py --dataset ukpolitics --feed coling \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v2/ukpolitics
```

Score `BeliefWMv3` and `BeliefWMv4` the same way:

```bash
uv run python scripts/evaluate_belief_wm_v3.py --dataset ukpolitics --feed coling \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v3/ukpolitics
uv run python scripts/evaluate_belief_wm_v4.py --dataset ukpolitics --feed coling \
    --seeds 0 1 2 --device cuda:1 --out outputs/evaluation_v4_cells2/ukpolitics
```

ruwar uses 6-hour windows from 2022-01-01 and its own recipe (`--window 6h --since 2022-01-01 --belief-dim 24 --prediction-slices 384`, plus `--stride-mix 1` for v1 and v2, and `--arms none` for v3 and v4, since it has no news feed). See [`evaluation`](src/beliefwm/evaluation/README.md) for the protocol, the forecasters and the results.

## Development

Every change must pass:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict .
uv run pytest -q
```

Tests run on the CPU with small tensors and fake LLM engines; none need a GPU or the datasets.

Two things worth knowing when comparing numbers bit for bit:

- On the CPU, PyTorch's multithreaded reductions can change the last bits of a gradient from one run to the next. Set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` when two runs must match exactly.
- One deliberate change from the earlier code: the linear field pulls each point toward the crowd's **weighted** mean (the old code ignored the weights). Results agree whenever the weights are equal; at stride 8, where the crowd is pushed eight times and fills with reservoir points, the reversion matrix's gradient differs by about 28%. Models trained with the 8/8/8/1 mix therefore differ visibly from the old ones.

## News

In `BeliefWMv2` news enters only through the mass head, which predicts how many people post next window; in `BeliefWMv3` it enters the predictor itself, which decides how many of each kind of author come back; in `BeliefWMv4` it enters the count equation of every prototype, adding the same amount to each, so it changes how many come but not who. An LLM rates each article for the expected **direction** of opinion change and the **attention** it would get; per window these become a three-number *action* (news volume, its surge, attention-weighted direction) for the **target** window (BeliefWMv3 and BeliefWMv4 read the volume and direction of both windows instead) — a what-if reading ("given this news tomorrow, how many people post tomorrow?"), not a forecast. A gate switches the news off in any fold where it does not validate on the training data. The earlier codebase also let the action move, reweight and renew the crowd inside the predictor, with no measurable effect; that is not carried over. See [`news`](src/beliefwm/news/README.md) and the [`evaluation`](src/beliefwm/evaluation/README.md#who-shows-up-beliefwmv2-and-the-news) results.

## Layout

```
src/beliefwm/
  data/        datasets: catalog, building from raw downloads, loading
  labeling/    LLM stance scoring, gold sets, model agreement, news reactions
  module/      networks: encoder, crowd, fields, predictors, mass head, prototypes
  loss/        losses: prediction, anti-collapse, user consistency
  model/       BeliefWMv1 to BeliefWMv4 and their batch types
  train/       windows, training loop, saving
  population/  the forecasting target: stance composition and histogram per window
  baselines/   classical forecasters of the population series
  evaluation/  out-of-sample scoring; the world model as a forecaster
  news/        news reactions per window, actions, the volume head and the news gate
scripts/       command-line entry points
tests/         mirrors src/beliefwm
datasets/      data (symlinks; not in git except gdelt/raw)
outputs/       training runs (not in git)
```
