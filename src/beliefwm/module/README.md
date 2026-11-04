# `beliefwm.module` — the world model's networks

The building blocks of the belief world model. Nothing here knows about losses or training; [`model`](../model/README.md) assembles these with [`loss`](../loss/README.md).

```
module/
├── encoder.py    post embedding → non-negative belief vector
├── pooling.py    post beliefs → one belief per author; a window's crowd state
├── measure.py    Measure: a crowd as weighted belief points
├── fields.py     velocity fields: where each point drifts
├── predictor.py  DensityPredictor: drift + diffusion + turnover
└── mass.py       MassHead: how many people the next window brings
```

## The pieces

**Encoder.** `Linear(384→128) → BatchNorm → GELU → Linear(128→d) → ReLU`. The ReLU makes every coordinate an *amount* that can be exactly zero, the sparse form the anti-collapse target asks for. The output bias starts at 0.1 so no dimension starts dead. `d` is 16 on texasgun and 24 on ruwar.

**Crowd.** A window's posts collapse to one belief per author (`user_means`), so prolific accounts count once. The authors form a `Measure`: points plus weights summing to one.

**Velocity field.** `LinearField` is `v(b) = A((1 − g)·b* + g·m − b)`: every point relaxes, at rates set by the matrix `A`, toward a mix of a learned attractor `b*` and the crowd's own weighted mean `m`. The eigenvalues of `A` say per direction whether the crowd contracts or polarises; `g` says whether the pull is external (0) or the crowd organising itself (1). New fields subclass `VelocityField`.

**Predictor.** One push of a crowd applies three terms:

| Term | What it means | Learned |
|---|---|---|
| drift | every point moves by the field | `A`, `b*`, `g` |
| diffusion | every point is jittered | noise scale (starts at 0.05) |
| turnover | a fraction of the mass is replaced by points from a learned reservoir | fraction (starts at 0.3), 128 reservoir points |

Turnover is not optional on this data: about 94% of a window's authors were not in the previous window. Every parameter starts at "nothing changes", so an untrained predictor is persistence, and the output is a weighted `Measure` whose last points are the reservoir.

**Mass head** (BeliefWMv2 only). The predictor keeps a crowd's total mass at one; `MassHead` predicts what that leaves out, the change of the log number of active authors over one push. It is one linear layer, starting at zero, reading the source crowd's state (`window_states`: per-dimension mean and variance of the author beliefs), the source window's log authors centred on the training mean (`set_center`), the target window's calendar phase, and optionally the news action.

## Usage

```python
import torch

from beliefwm.module.encoder import BeliefEncoder, EncoderConfig
from beliefwm.module.measure import Measure
from beliefwm.module.pooling import user_means
from beliefwm.module.predictor import DensityPredictor

encoder = BeliefEncoder(EncoderConfig(belief_dim=16))
predictor = DensityPredictor(belief_dim=16)

embeddings = torch.randn(500, 384)  # one window's posts
post_user = torch.randint(0, 60, (500,))  # author slot of each post
crowd = Measure.uniform(user_means(encoder(embeddings), post_user, num_users=60))

next_crowd = predictor(crowd, torch.Generator().manual_seed(0))  # 60 moved + 128 reservoir points
smaller = next_crowd.resample(100, torch.Generator().manual_seed(1))
predictor.summary()  # turnover, diffusion, g, eigenvalues of A, b*
```

## Checked against the old code

With the same seed the initial weights are identical, and with the same parameters every output — encoder, author means, one and two pushes, resampling — is identical, with one deliberate exception: the field pulls toward the crowd's **weighted** mean, where the old code took an unweighted mean. The two agree whenever all weights are equal (any crowd built from data); they differ once a pushed crowd, which contains reservoir points of other weights, is pushed again.

## Not here

The mean-field predictor on pooled statistics, the 1-D opinion head, the MLP, potential and kernel fields, flow matching, multi-step integration, and news moving or reweighting the crowd inside the push — all tried in the old code and not part of its final model.
