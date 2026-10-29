# `beliefwm.model` — complete world models

```
model/
├── belief_wm_v1.py  BeliefWMv1: encoder + predictor + losses, without news
├── config.py        its configuration (the texasgun recipe by default)
└── batch.py         WindowBatch and TransitionBatch: windows collated for one pass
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
terms = model.loss(batch, LossRandomness(torch.Generator().manual_seed(2), np.random.default_rng(1)))
terms.values()                         # {"prediction": ..., "anticollapse": ..., "user_consistency": ...}
torch.autograd.backward(terms.total)

model.eval()
window = index.window(200)
crowd = model.crowd(torch.from_numpy(np.asarray(index.embeddings[window.rows], dtype=np.float32)),
                    torch.from_numpy(window.post_user), window.num_users)
future = model.rollout(crowd, horizon=8, generator=torch.Generator().manual_seed(0))
```

## Checked against the old code

On eight pairs of real texasgun 3-hour windows (15,491 source posts, 12,531 source authors), at strides 1 and 8, compared with the old training loop's loss step: the three loss values are identical, and with the old unweighted crowd mean so are the gradients of all twelve parameter tensors. This needs a single CPU thread (`OMP_NUM_THREADS=1`): with several threads the old code's own encoder gradients differ between runs in the last bits. With the weighted crowd mean used here, the reversion matrix's gradient differs from the old code's by 28% at stride 8.

## Not here

The news "mass channel" (a head predicting the next window's number of authors from the crowd and a news action) and the gate that switches news off; see the [repository README](../../../README.md#news-in-the-earlier-codebase).
