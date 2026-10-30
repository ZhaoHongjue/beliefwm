"""Classical forecasters of the population's opinion composition.

Each predicts the next window's three-class composition and stance histogram of a
:class:`~beliefwm.population.series.PopulationSeries`, one step ahead or free-running.

* :mod:`.base` -- the interface every baseline implements.
* :mod:`.constant` -- the training-period average, forever.
* :mod:`.persistence` -- the next window looks like this one.
* :mod:`.arima` -- ARIMA(p, d, 0) on log-ratio coordinates, order chosen by AIC.
* :mod:`.noisy_voter` -- mean reversion to an attractor with free overdispersion.
* :mod:`.likelihood` -- multinomial and Dirichlet-multinomial likelihoods.
* :mod:`.simplex` -- shares to log-ratio coordinates and back.
"""
