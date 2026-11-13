"""Beliefs from reactions: who endorsed what, a belief map learned from it, and how it moves.

* :mod:`beliefwm.reactions.tables` turns a Twitter export into items (tweets with
  text) and events (a user posted, retweeted, replied to or quoted an item).
* :mod:`beliefwm.reactions.belief_map` is the encoder: a language model's embedding
  of a tweet goes to a point on a low-dimensional belief map, trained so that one
  half of what a user endorsed predicts the other half (a JEPA over endorsements).
* :mod:`beliefwm.reactions.sampling` and :mod:`beliefwm.reactions.fit` train it.
* :mod:`beliefwm.reactions.dynamics` measures how beliefs move on the map: the
  split of every aggregate shift into who speaks and who moved, and the filter
  that follows one person.
* :mod:`beliefwm.reactions.scoring` checks a map against external labels.
"""
