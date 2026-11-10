# `beliefwm.model` — complete world models

```
model/
├── belief_wm_v1.py  BeliefWMv1: encoder + predictor + losses, without news
├── belief_wm_v2.py  BeliefWMv2: BeliefWMv1 + a mass head that can read news
├── belief_wm_v3.py  BeliefWMv3: encoder + reweighting predictor; the news enters the prediction
├── belief_wm_v4.py  BeliefWMv4: encoder + counts on learned prototypes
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

## BeliefWMv3

A new design, not a port of the old code. BeliefWMv1's predictor moves every author one window forward, then patches the fact that about 94% of the next window's authors are new with noise and a reservoir of learned points; BeliefWMv2 then bolts a mass head on the side to say how many come, and the news reaches only that head. BeliefWMv3 replaces both with one [`ReweightingPredictor`](../module/README.md): today's authors stay where they are, and each gets a weight for how many people like them post tomorrow. The weights' sum is tomorrow's number of authors and their proportions tomorrow's composition, so the news acts inside the prediction and can bring more of some kinds of people than of others.

The weight is a ratio of two days' activity. Behind the forum stands a population whose members post or not depending on who they are and on the day, so today's authors are that population thinned by today's activity and tomorrow's by tomorrow's:

```
log w_i = f(x_i, day t+1) − f(x_i, day t) − κ (log N_t − mean log N)
```

`f` is a small network reading one author's belief and one day's calendar phase and news. It sees no statistic of the crowd, so it cannot tell the training days apart, and where two days look alike every weight is the same and the composition stays today's. `κ` is the forum's pull back to its usual size.

`loss` takes consecutive window pairs (stride 1) with a `VolumeBatch` that carries both windows' calendar phases (`phase` and `source_phase`) and returns three terms:

- **prediction**: sliced Wasserstein distance between today's authors, weighted by the prediction and normalised to one, and tomorrow's authors, each weighing the same; averaged over the batch;
- **mass**: squared error of the predicted change of log authors, `log Σ weights − log N_today`, against the observed one;
- **anticollapse**: RDMReg on every post belief, as in BeliefWMv1.

No user consistency: it acts only when one author posts several times in a window. Both windows go through the same encoder, with gradients on both sides.

| Setting | Default |
|---|---|
| `encoder` | BeliefWMv1's (16-dimensional beliefs) |
| `predictor.hidden` | 64 |
| `predictor.news_dim` | 0 (no news); 2 with the news of [`paired_actions`](../news/README.md) (attention mass and pressure of each day) |
| `prediction_slices` | 256 |
| `weights` | prediction 1, mass 1, anti-collapse 1 |

`users(windows)` gives each window's authors and `log_weights(users, windows, log_users, phase, next_phase, action)` their log weights tomorrow; an untrained model gives every author weight one ("tomorrow is today"). There is no old code to compare with; the tests check that the untrained model's losses are those of "tomorrow is today", that the mass is the change of the weights' sum, and that gradients reach the encoder and the predictor.

An earlier version of BeliefWMv3 fed `f` the crowd's own state (per-dimension mean and variance of the beliefs, and log authors) next to the author's belief. It was the best forecaster on r/ukpolitics but memorised the training days on small corpora: on russophobia its training mass error fell to 0.002 while the test error stayed at 0.13, and it lost to persistence. Taking the crowd out of `f` cured that.

## BeliefWMv4

BeliefWMv3 weighs every author on their own, which is hard to inspect. BeliefWMv4 sees the crowd as counts on `K = 32` learned **prototypes** in belief space (a [`PrototypePredictor`](../module/README.md)). Every author goes softly to the prototypes near them, `a_ik = softmax_k(−|x_i − c_k|² / τ)`, so a window's count of kind `k` is `n_k = Σ_i a_ik` and the counts add up to the authors. Every kind's count tomorrow is predicted from its own:

```
log n̂_k(t+1) = log n_k(t) + f(c_k, log n_k(t), d_t, d_t+1)
```

with `d` a day's calendar phase and news and `f` one linear map shared by every kind, starting at zero. `f` sees one kind at a time and no statistic of the crowd; a negative weight on `log n_k` pulls a kind back toward the usual size.

`loss` takes the same batches as BeliefWMv3's and returns the same three terms; the prediction loss compares the prototypes weighted by their predicted proportions, `softmax(log n̂)`, with tomorrow's authors, which also keeps the prototypes where the authors are. The mass is `log Σ_k n̂_k − log N_today`. For the evaluation every author carries their kinds' predicted change, `log w_i = log Σ_k a_ik n̂_k / n_k` (`log_weights`, with BeliefWMv3's signature), so the weights add up to the predicted counts.

| Setting | Default |
|---|---|
| `encoder` | BeliefWMv1's (16-dimensional beliefs) |
| `predictor.count` | 32 prototypes |
| `predictor.cells_per_user` | 2.0: `τ` is set so an author goes to two prototypes on average |
| `predictor.news_dim` | 0 (no news); 2 with the paired news |
| `prediction_slices`, `weights` | as BeliefWMv3 |

The prototypes start on authors of the training windows (`PrototypePredictor.set_prototypes`), and the trainer sets `τ` again at the start of every epoch (`fit_temperature`). `τ` is found by bisection on the spread it gives, measured as the exponential of the entropy of an author's assignment, because in 16 dimensions an author's nearest and second-nearest prototypes are almost equally far (the second only 11–19% farther): a temperature set from the nearest distance itself, the first version's rule, spread an author over 5–9 prototypes, and recomputing that rule on a trained model would have given 25–28.

Because `f` is linear and its calendar and news terms do not multiply the prototype's position, the news adds the same amount to every kind's log count: in BeliefWMv4 the news can change how many people come but not who. See the [evaluation](../evaluation/README.md#beliefwmv3-and-beliefwmv4) for what that costs.
