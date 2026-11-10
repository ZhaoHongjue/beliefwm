# `beliefwm.train` — training world models

```
train/
├── windows.py   a dataset cut into time windows and paired into transitions
├── config.py    TrainConfig: training settings (the texasgun recipe by default)
├── trainer.py   train(): the training loop
└── saving.py    save_model / load_model
```

The command-line entry point is [`scripts/train_belief_wm_v1.py`](../../../scripts/train_belief_wm_v1.py).

## Windows

`WindowIndex` cuts a dataset's posts into fixed-width windows counted from the earliest post and drops windows with fewer than 30 distinct authors. An optional `since` drops older posts first, and the windows are then counted from the earliest post kept — ruwar needs `since=utc_date("2022-01-01")`, because its corpus holds a few back-filled posts from as early as 2009. A **step** is a window whose successor is the very next window in time; a pair across a gap left by a dropped window is never trained on. Within a window, posts are grouped by author code. Only the embeddings, post times and author codes are read — no stance scores.

On texasgun at 3 hours: 296 windows, none dropped, 295 steps. On ruwar at 6 hours from 2022-01-01: 1754 windows (103 dropped), 1753 steps.

```python
from beliefwm.data.catalog import get_dataset
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.train.windows import WindowIndex

index = WindowIndex.from_store(EmbeddingStore.load(get_dataset("texasgun").embeddings_dir()), "3h")
index.num_windows, index.steps().size  # (296, 295)
index.window(0)  # rows, post_user, num_users
index.transitions(index.steps()[:4], stride=8, device="cpu")  # a TransitionBatch
```

## The training loop

`train(model_config, index, steps, config)` builds a new `BeliefWMv1` and trains it on transitions out of `steps`. Each epoch shuffles the usable sources; each batch draws one stride from the stride mix, pairs its sources with the windows that many steps later, and takes one AdamW step on the summed losses. With a stride of `k`, only sources whose next `k` steps all lie in `steps` are used — on texasgun's first half, 140 of 147.

| Setting | Default |
|---|---|
| `epochs` | 60 |
| `batch_size` | 32 window pairs |
| `lr`, `weight_decay` | 1e-3, 1e-4 (AdamW) |
| schedule | cosine from `lr` to `0.1 × lr` |
| `grad_clip` | 1.0 |
| `stride_mix` | (8, 8, 8, 1): stride 8 three batches in four |
| `seed`, `device` | 0, `"cpu"` |

Training at stride 8 (one day of 3-hour windows) three quarters of the time made long free-running forecasts better in the old experiments without hurting one-step ones.

A run is reproducible from its seed: the global torch generator (initial weights, diffusion noise), one numpy stream for shuffling and strides, one for the anti-collapse target samples, one torch generator for every projection direction.

```python
from pathlib import Path

from beliefwm.model.config import BeliefWMv1Config
from beliefwm.train.config import TrainConfig
from beliefwm.train.saving import load_model, save_model
from beliefwm.train.trainer import train

steps = index.steps()
result = train(BeliefWMv1Config(), index, steps[: steps.size // 2], TrainConfig(device="cuda:1"))
result.history[-1]  # EpochLosses(prediction, anticollapse, user_consistency)
save_model(result.model, Path("outputs/run/model.pt"))
model = load_model(Path("outputs/run/model.pt"))
```

A saved model is one file holding its configuration and parameters, loaded with `torch.load(weights_only=True)`.

### BeliefWMv2

Pass a `BeliefWMv2Config` and `train` builds a [BeliefWMv2](../model/README.md). Each batch then also carries the pairs' active authors (from `WindowIndex.users_per_window`), the target windows' calendar phase and, with `actions=` (a `(K, 3)` array, one news action per transition), the action of each source's first push. The mass head's log-users input is centred on the mean over the training steps. The action width must match `action_dim`. `EpochLosses.mass` holds the mass loss; `save_model` and `load_model` handle both models.

```python
from beliefwm.model.config import BeliefWMv2Config

result = train(BeliefWMv2Config(), index, steps, TrainConfig(stride_mix=(1,)), actions=None)
```

### BeliefWMv3

Pass a `BeliefWMv3Config` and `train` builds a [BeliefWMv3](../model/README.md). Batches carry the same active authors and optional actions as for BeliefWMv2, plus the calendar phase of both windows (`VolumeBatch.source_phase`); the actions are `(K, 4)`, both days' news ([`paired_actions`](../news/README.md)). The predictor's log-users input is centred on the training mean. BeliefWMv3 trains on consecutive windows only, so the stride mix must be `(1,)`. `EpochLosses.user_consistency` is `None` (it has no such term) and `EpochLosses.mass` holds the mass loss.

### BeliefWMv4

Pass a `BeliefWMv4Config` and `train` builds a [BeliefWMv4](../model/README.md), with the same batches and stride rule as BeliefWMv3. Before the first epoch the prototypes are put on authors of up to one batch of random training windows, drawn from their own generator (seed + 3). At the start of every later epoch the temperature is set again on the authors of another such batch, encoded in eval mode, the way the evaluation reads the model, so the spread of the assignment keeps to `cells_per_user` while the encoder and the prototypes move. `save_model` and `load_model` handle all four models.

## From the command line

```bash
uv run python scripts/train_belief_wm_v1.py --dataset texasgun --train-fraction 0.5 \
    --device cuda:1 --out outputs/belief_wm_v1/texasgun-fold0-seed0
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | (required) | a catalog dataset name |
| `--out` | (required) | output directory: `model.pt` and `training.json` |
| `--window` | `3h` | window width |
| `--min-users` | 30 | drop windows with fewer authors |
| `--since` | none | drop posts before this UTC date, `YYYY-MM-DD` |
| `--train-fraction` | 1.0 | train on this share of the steps, from the start |
| `--belief-dim`, `--prediction-slices`, `--epochs`, `--stride-mix` | recipe | override the recipe |
| `--seed`, `--device` | 0, `cpu` | |

## Checked against the old code

- **Windows**: the 296 texasgun windows and 295 steps match the old ones post for post, including the order of posts and the author slots; so do ruwar's 1754 windows and 1753 steps (6 hours, from 2022-01-01).
- **Training**: two epochs on 40 steps, at stride 1 and with the 8/8/8/1 mix, give identical parameters and identical per-epoch losses (single CPU thread, old unweighted crowd mean) — on texasgun with the texasgun recipe, and on ruwar with 24-dimensional beliefs and 384 slices.
- **A full run**: 60 epochs on texasgun's first half with the recipe took 1 min 45 s on an RTX A5000. Its loss curve tracks the old run's closely, ending at prediction 0.0728 / anti-collapse 0.0521 / user consistency 0.1737 against the old 0.0703 / 0.0515 / 0.1735; the small gap is expected from the weighted crowd mean and multithreaded arithmetic.

## Not here

Evaluation (what a trained model forecasts, against which baselines) and the per-fold checkpoint cache: see [`evaluation`](../evaluation/README.md). The news gate, which decides before training whether a fold's model sees the news: see [`news`](../news/README.md).
