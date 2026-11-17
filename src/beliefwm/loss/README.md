# `beliefwm.loss` — the training losses

The three losses the belief world model trains on, as pure functions of tensors. Which windows are compared, how often a crowd is pushed before a comparison and how the terms are weighted belong to [`model`](../model/README.md) and [`train`](../train/README.md).

```
loss/
├── prediction.py        predicted crowd vs observed crowd
├── anticollapse.py      the beliefs' distribution vs a fixed sparse target
├── sigreg.py            the beliefs' distribution vs an isotropic Gaussian
├── user_consistency.py  one person's posts together, different people apart
├── volume.py            predicted vs observed change in the number of active users
└── slicing.py           random projection directions shared by the sliced losses
```

| Loss | Question it asks | Weight in BeliefWMv1 |
|---|---|---|
| prediction | Is the pushed crowd shaped like the crowd that actually came? | 1.0 |
| anti-collapse (RDMReg) | Are the beliefs spread like the target, so the encoder cannot output a constant? | 1.0 |
| user consistency | Do one author's posts sit together while different authors sit apart? | 0.3 |
| mass (BeliefWMv2 only) | Did the mass head predict how many authors the next window has? | 1.0 |

## Prediction: sliced Wasserstein

Both crowds are projected onto random unit directions (256 by default) and their one-dimensional quantile functions are compared along each. The distance is computed **exactly**: cutting `[0, 1]` at the breakpoints of both cumulative weight curves makes the integral a finite sum. This compares crowds of different sizes, and it keeps the predicted crowd's **weights differentiable**, so the predictor's turnover fraction can learn. No mean, variance or histogram is compared — the whole distribution is.

## Anti-collapse: RDMReg

A world model trained only to predict its own next state can win by encoding every post the same way. Instead of a stop-gradient or a slowly-updated target network, the beliefs of all posts in a batch must be distributed like a fixed target: the **Rectified Generalized Gaussian** `ReLU(X)`, `X ~ GN_p(mean_shift, σ)`, with `σ` solved so the rectified variable has unit variance. The default `p = 1`, `mean_shift = 0` makes half of each coordinate exactly zero. The loss is a sliced two-sample Wasserstein-2 distance between the batch and a fresh target sample of the same size (Rectified LpJEPA, Kuang et al.).

## Anti-collapse, dense: SIGReg

The regulariser of LeJEPA and LeVJEPA, used only by the prototype-free person losses of [`v6`](../v6/README.md). The batch is projected onto random unit directions and, along each, its empirical characteristic function is compared with a standard Gaussian's (the Epps-Pulley statistic, trapezoidal quadrature on 17 frequencies in `[0, 3]`), times the batch size as in the LeJEPA reference code. Its target is dense and signed where RDMReg's is sparse and non-negative.

## User consistency

Inside each window, how far posts sit from their author's mean, divided by how far authors sit from the window's mean. Within a window everyone posts about the same events; what separates authors is opinion and style, so lowering this ratio anchors the directions stance lives in. The only supervision is who wrote which post. In the old experiments this term was what made the 16-dimensional beliefs carry more linearly-readable stance than the 384-dimensional sentence embeddings they come from.

## Usage

```python
import numpy as np
import torch

from beliefwm.loss.anticollapse import TargetConfig, rdmreg
from beliefwm.loss.prediction import sliced_wasserstein
from beliefwm.loss.slicing import unit_directions
from beliefwm.loss.user_consistency import user_consistency
from beliefwm.module.measure import Measure
from beliefwm.module.pooling import user_means

beliefs = torch.rand(200, 16)  # posts of two windows
post_user = torch.randint(0, 40, (200,))
user_window = (torch.arange(40) >= 20).long()  # authors 0-19 in window 0, 20-39 in window 1
users = user_means(beliefs, post_user, 40)

directions = unit_directions(16, 256, torch.Generator().manual_seed(0))
prediction = sliced_wasserstein(Measure.uniform(users[:20]), users[20:], directions)
anticollapse = rdmreg(
    beliefs, TargetConfig(), torch.Generator().manual_seed(1), np.random.default_rng(2)
)
consistency = user_consistency(beliefs, post_user, users, user_window, num_windows=2)
```

## Checked against the old code

For the same inputs and seeds, every value and gradient is identical: the sliced distance (and its gradients to the points, the weights and the observed crowd), RDMReg for three target shapes (Laplace, Gaussian, a general shape with a shift), the target scale and zero fraction, and user consistency.

## Not here

The VICReg variance and covariance terms, window-state matching, split-half consistency, nuisance decorrelation and flow matching — none were part of the old final configuration.
