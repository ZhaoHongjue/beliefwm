# `beliefwm.model` — complete world models

```
model/
├── belief_wm_v1.py  BeliefWMv1: encoder + predictor + losses, without news
├── belief_wm_v2.py  BeliefWMv2: BeliefWMv1 + a mass head that can read news
├── config.py        their configurations (the texasgun recipe by default)
└── batch.py         WindowBatch, TransitionBatch, VolumeBatch: windows collated for one pass
```

## BeliefWMv1

The belief world model as it ran on texasgun, without news. It holds a [`BeliefEncoder`](../module/README.md) and a [`DensityPredictor`](../module/README.md) and computes the three [losses](../loss/README.md).

| Method | What it does |
|---|---|
| `crowd(embeddings, post_user, num_users)` | one window's posts → a crowd of author beliefs |
| `step(crowd, generator)` | the crowd one window later |
| `rollout(crowd, horizon, generator, cap=4096)` | the model running on its own; crowds larger than `cap` are resampled |
| `loss(batch, randomness)` | the weighted losses of a batch of window pairs |

`loss` encodes the source and the target windows with the same encoder — gradients flow through both, with no stop-gradient and no target network — pushes each source crowd `stride` times, and returns:

- **prediction**: sliced Wasserstein distance from each pushed crowd to its target crowd, averaged over the batch;
- **anticollapse**: RDMReg on every post belief of the batch, source and target alike;
- **user_consistency**: the within/across-author ratio, averaged over the source and target windows.

The three random streams it draws from (projection directions, the anti-collapse target sample, the diffusion noise) are passed in as `LossRandomness`, so a seed fixes the result. Leaving `noise` as `None` uses torch's global generator, as the training loop does.

## Configuration

`BeliefWMv1Config()` is the texasgun recipe:

| Setting | Default | On ruwar |
|---|---|---|
| `encoder.belief_dim` | 16 | 24 |
| `encoder.hidden` | 128 | 128 |
| `prediction_slices` | 256 | 384 |
| `target` (anti-collapse) | Laplace, half zeros, 64 slices | same |
| `predictor` | diffusion 0.05, turnover 0.3, 128 reservoir points | same |
| `weights` | prediction 1, anti-collapse 1, user consistency 0.3 | same |

## Batches

A `WindowBatch` holds several windows: post embeddings, each post's author slot, each author's window slot. Authors must be grouped by window in window order, and every window needs at least one author; both are checked on construction. A `TransitionBatch` pairs source window `i` with target window `i`, `stride` windows later. [`train.windows.WindowIndex`](../train/README.md) builds both from a dataset.

## Usage

```python
import numpy as np
import torch

from beliefwm.data.catalog import get_dataset
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.model.belief_wm_v1 import BeliefWMv1, LossRandomness
from beliefwm.train.windows import WindowIndex

index = WindowIndex.from_store(EmbeddingStore.load(get_dataset("texasgun").embeddings_dir()), "3h")
batch = index.transitions(np.arange(100, 108), stride=1, device="cpu")

model = BeliefWMv1()
terms = model.loss(
    batch, LossRandomness(torch.Generator().manual_seed(2), np.random.default_rng(1))
)
terms.values()  # {"prediction": ..., "anticollapse": ..., "user_consistency": ...}
torch.autograd.backward(terms.total)

model.eval()
window = index.window(200)
crowd = model.crowd(
    torch.from_numpy(np.asarray(index.embeddings[window.rows], dtype=np.float32)),
    torch.from_numpy(window.post_user),
    window.num_users,
)
future = model.rollout(crowd, horizon=8, generator=torch.Generator().manual_seed(0))
```

## Checked against the old code

On eight pairs of real texasgun 3-hour windows (15,491 source posts, 12,531 source authors), at strides 1 and 8, compared with the old training loop's loss step: the three loss values are identical, and with the old unweighted crowd mean so are the gradients of all twelve parameter tensors. This needs a single CPU thread (`OMP_NUM_THREADS=1`): with several threads the old code's own encoder gradients differ between runs in the last bits. With the weighted crowd mean used here, the reversion matrix's gradient differs from the old code's by 28% at stride 8.

## BeliefWMv2

BeliefWMv1 keeps every crowd's mass at one, so it says nothing about how many people post next window — and that is where news acts (see [`news`](../news/README.md)). BeliefWMv2 adds a [`MassHead`](../module/README.md): a linear map from the source crowd's state (per-dimension mean and variance of its author beliefs), the source window's log users (centred on the training mean), the target window's calendar phase and, optionally, the transition's news action, to the change of log active users over one push. The head starts at zero ("as many as now").

`loss` adds a fourth term:

- **mass**: squared error of the predicted change of log active users over each pair's first push, weighted by `mass_weight` (1.0).

It is trained jointly, so its gradient reaches the encoder: the belief space is asked to carry what predicts who shows up. The news reaches **only** the mass head; the push is BeliefWMv1's. A `TransitionBatch` for BeliefWMv2 carries a `VolumeBatch`: source log users, the observed change (computed in double precision, then cast), the target phase and the action.

| Setting | Default |
|---|---|
| `base` | `BeliefWMv1Config()` |
| `mass_weight` | 1.0 |
| `action_dim` | 0 (no news); 3 with the news action |

`mass_change(states, log_users, phase, action)` evaluates the head. A BeliefWMv2 is a BeliefWMv1, so everything that runs a BeliefWMv1 (crowds, pushes, the evaluation readouts) runs it too.

## Checked against the old code

**BeliefWMv1**: on eight pairs of real texasgun 3-hour windows (15,491 source posts, 12,531 source authors), at strides 1 and 8, compared with the old training loop's loss step: the three loss values are identical, and with the old unweighted crowd mean so are the gradients of all twelve parameter tensors. This needs a single CPU thread (`OMP_NUM_THREADS=1`): with several threads the old code's own encoder gradients differ between runs in the last bits. With the weighted crowd mean used here, the reversion matrix's gradient differs from the old code's by 28% at stride 8.

**BeliefWMv2** (no news): two epochs on 40 real r/ukpolitics daily steps against the old trainer with the mass channel on (single thread, old unweighted crowd mean). The old code evaluated the mass head one window at a time; this one evaluates the batch in one matrix product, which is the same arithmetic in a different order. With the one-window-at-a-time evaluation patched in, all 18 parameter tensors and all four losses of both epochs are identical; as written, the mass head's first gradient differs by 1e-8, which Adam amplifies on the parameters with near-zero gradients (the bias before BatchNorm) to 3e-3 after two epochs. The crowd states must be computed before the prediction loss for this match: autograd then sums the encoder's gradient contributions in the old order.
