"""Complete world models, assembled from :mod:`beliefwm.module` and :mod:`beliefwm.loss`.

* :mod:`.belief_wm_v1` -- BeliefWMv1, the belief world model without news.
* :mod:`.belief_wm_v2` -- BeliefWMv2: BeliefWMv1 plus a mass head that can read news.
* :mod:`.belief_wm_v3` -- BeliefWMv3: a reweighting predictor; the news enters the prediction.
* :mod:`.config` -- their configurations (texasgun recipe by default).
* :mod:`.batch` -- windows of posts collated for one pass.
"""
