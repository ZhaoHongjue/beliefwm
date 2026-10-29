"""The world model's networks.

* :mod:`.encoder` -- post embedding -> non-negative belief vector.
* :mod:`.pooling` -- post beliefs -> one belief per user.
* :mod:`.measure` -- a crowd as a weighted cloud of belief points.
* :mod:`.fields` -- velocity fields: where each point drifts.
* :mod:`.predictor` -- drift, diffusion and turnover: the crowd one window later.

Losses and training live elsewhere; this package only defines the networks.
"""
