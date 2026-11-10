"""The world model's networks.

* :mod:`.encoder` -- post embedding -> non-negative belief vector.
* :mod:`.pooling` -- post beliefs -> one belief per user; a window's crowd state.
* :mod:`.measure` -- a crowd as a weighted cloud of belief points.
* :mod:`.fields` -- velocity fields: where each point drifts.
* :mod:`.predictor` -- drift, diffusion and turnover: the crowd one window later.
* :mod:`.mass` -- the change of the number of active users over one push.
* :mod:`.reweighting` -- who of today's crowd comes back tomorrow, and how many.

Losses and training live elsewhere; this package only defines the networks.
"""
