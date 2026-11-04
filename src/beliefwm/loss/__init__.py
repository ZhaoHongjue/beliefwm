"""The world model's losses, as pure functions of tensors.

* :mod:`.prediction` -- predicted crowd vs observed crowd (sliced Wasserstein).
* :mod:`.anticollapse` -- the beliefs' distribution vs a fixed sparse target (RDMReg).
* :mod:`.user_consistency` -- one person's posts together, different people apart.
* :mod:`.volume` -- predicted vs observed change in the number of active users.
* :mod:`.slicing` -- the random projection directions the sliced losses share.

Which windows are compared, how often the crowd is pushed before a comparison,
and how the terms are weighted belong to training, not here.
"""
