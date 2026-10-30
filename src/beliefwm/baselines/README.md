# `beliefwm.baselines` — classical forecasters

Four classical models of how a [population series](../population/README.md) moves. Each predicts the next window's three-class composition and its 41-bin stance histogram, either one step ahead from the observed window or free-running from one origin. They are what the world model has to beat.

```
baselines/
├── base.py         Baseline: the interface every forecaster implements
├── constant.py     the training average, forever
├── persistence.py  the next window looks like this one
├── arima.py        ARIMA(p, d, 0) on log-ratio coordinates
├── noisy_voter.py  mean reversion with free overdispersion
├── likelihood.py   multinomial and Dirichlet-multinomial likelihoods
└── simplex.py      shares ↔ log-ratio coordinates
```

## The four models

| Model | Composition forecast | Histogram forecast | Parameters |
|---|---|---|---|
| `constant` | the training targets' pooled composition, always | their pooled histogram | 3 |
| `persistence` | the source window's composition | the source window's histogram | 1 |
| `arima` | ARIMA(p, d, 0) on the two log-ratio coordinates; `(p, d)` chosen by AIC over `d ∈ {0, 1}`, `p + d ≤ 3`; persistence where the lags cross a gap | the same order, one equation per bin log-ratio | 2(p+1)+1 |
| `noisy-voter` | `(1 − r)·s + r·a`: close a fraction `r` of the gap to a fixed attractor `a` | one least-squares rate toward the mean training histogram | 4 |

Every model also has a **concentration** `κ` for the likelihood of the observed class counts: a window scatters as if drawn from `κ` independent opinions instead of from its active authors. In the noisy voter model herding cancels out of the drift and shows up only here, so a `κ` far below the number of authors is the population-level trace of social influence (or of common shocks: aggregate data cannot tell the two apart). Rate, attractor and `κ` of the noisy voter are fitted jointly by maximum likelihood; the others fit `κ` alone by a one-dimensional search.

A free run (`rollout`, `rollout_density`) sees only the origin window and feeds every forecast back in as the next input; ARIMA's lags are filled with its own forecasts, so a free run never reads an observed window after the origin.

## Usage

```python
from beliefwm.baselines.arima import ArimaBaseline
from beliefwm.baselines.constant import ConstantBaseline
from beliefwm.baselines.noisy_voter import NoisyVoterBaseline
from beliefwm.baselines.persistence import PersistenceBaseline
from beliefwm.data.catalog import get_dataset
from beliefwm.population.load import load_series

series = load_series(get_dataset("texasgun"), "3h")
steps = series.steps()
train, test = steps[:147], steps[147:177]

for baseline in (ConstantBaseline(), PersistenceBaseline(), ArimaBaseline(), NoisyVoterBaseline()):
    fitted = baseline.fit(series, train)  # a fitted copy; the original is untouched
    shares = fitted.predicted_shares(series, test)  # (30, 3)
    density = fitted.predicted_density(series, test)  # (30, 41)
    log_likelihood = fitted.log_likelihoods(series, test).mean()
    free_run = fitted.rollout(series, int(test[0]), 24)  # (24, 3)
    print(fitted.name, fitted.parameters(), round(float(log_likelihood), 3))
```

Splitting the steps into folds and turning forecasts into error metrics belongs to evaluation, which is not carried over yet.

## Checked against the old code

On texasgun (3 h), ruwar (6 h, since 2022-01-01) and ukpolitics (1 day), in each of the old five expanding-window folds, every fitted parameter, one-step composition and histogram, per-step log-likelihood and 24-window free run (composition and histogram) is identical to the old code's: 428 arrays, bit for bit. Scored with the old metric functions, texasgun reproduces the old report:

| Model | class W1 | density W1 | density MMD | log-likelihood / window |
|---|---|---|---|---|
| constant | 0.2066 | 0.1440 | 0.1979 | −11.893 |
| persistence | 0.1093 | 0.0776 | 0.1146 | −10.726 |
| arima | 0.1075 | 0.1024 | 0.1453 | −10.645 |
| noisy-voter | 0.1112 | 0.0802 | 0.1129 | −10.687 |

## Not here

`independent` (the noisy voter with its concentration pinned to independent sampling), the covariate-driven `noisy-voter-field`, the embedding-ridge control and the continuum (kinetic) models — present in the old code, not requested here.
