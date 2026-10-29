"""Scoring posts' stance with a language model, and checking the scores.

* :mod:`.topics` -- what is judged: each topic's poles, rubric and examples.
* :mod:`.prompts` -- how the model is asked; the six prompt variants compared.
* :mod:`.models` -- which language models score.
* :mod:`.rating` -- reading a score from next-token probabilities (pure math).
* :mod:`.scorer` -- running a model with vLLM on a batch of posts.
* :mod:`.score_dataset` -- scoring a whole dataset in resumable shards.
* :mod:`.gold` -- hand-labelled posts and how scores are judged against them.
* :mod:`.agreement` -- how much different models' scores agree.
* :mod:`.news_reaction` -- an LLM's prior on the public's reaction to news.

Reading finished scores is :mod:`beliefwm.data.load.scores`.
"""
