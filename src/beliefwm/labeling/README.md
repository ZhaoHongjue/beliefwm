# `beliefwm.labeling` — LLM stance scores

An instruction-tuned LLM rates each post's stance toward the dataset's topic on a 1–5 scale. The rating is not *written* by the model: one forward pass gives the probabilities of the next token being `1`…`5`, and the score is their expected value mapped onto `[-1, 1]`. No sampling, so a score is reproducible (to about ±0.02 across batch sizes, from GPU arithmetic).

Stance scores are **evaluation material only**: they never enter world-model training.

```
labeling/
├── topics.py         the four topics: poles, 1–5 rubric, worked examples
├── prompts.py        topic + post → chat prompt; the six prompt variants compared
├── models.py         the four scoring LLMs
├── rating.py         next-token log-probabilities → score (pure math)
├── scorer.py         VLLMScorer: run an LLM on a batch of posts
├── score_dataset.py  score a whole dataset in resumable shards
├── gold.py           hand-labelled gold sets and how scores are judged against them
├── agreement.py      how much models agree with each other
└── news_reaction.py  an LLM's prior on how the public reacts to a news article
```

Reading finished scores is [`beliefwm.data.load.scores`](../data/README.md#loading); this package produces them.

## Topics, prompts, models

| Topic | Used by |
|---|---|
| `gun_control` | texasgun |
| `russia_ukraine` | ruwar, russophobia |
| `liz_truss` | uk_liz_truss, ukpolitics, unitedkingdom |
| `brexit_2019` | ukpolitics2019 |

Models: `qwen3-8b`, `llama3.1-8b`, `glm4-9b` (one 24 GB card each) and `qwen3-14b` (two cards). Every stored score store was made by one of them.

The default prompt is **`rubric+rules`**: the topic's per-rating rubric plus nine decision rules, no worked examples. It won a comparison of six variants against 400 hand-labelled posts (pooled sign accuracy 0.677; the original short 1–9 prompt reached 0.509, below always guessing the majority class). The other five variants are kept as the evidence.

## Scoring a dataset

Needs `uv sync --extra vllm` and a GPU.

```python
from beliefwm.data.catalog import get_dataset
from beliefwm.labeling.models import get_model
from beliefwm.labeling.score_dataset import merge_shards, score_shard
from beliefwm.labeling.scorer import EngineConfig, VLLMScorer
from beliefwm.labeling.topics import get_topic

spec = get_dataset("ukpolitics")
scorer = VLLMScorer(get_model("qwen3-8b").hub_id, get_topic(spec.topic), engine_config=EngineConfig())
model_dir = spec.scores_dir() / "qwen3-8b"

# One process per GPU, each with its own shard; an interrupted shard resumes where it stopped.
score_shard(spec.posts_path(), model_dir, scorer, topic_key=spec.topic,
            model_slug="qwen3-8b", shard=0, num_shards=2)
# ... shard 1 on the other GPU, then:
merge_shards(model_dir, 2)
```

With one shard, `score_shard` writes the final `merged/` store directly. A model on two GPUs (`qwen3-14b`) needs `EngineConfig(tensor_parallel_size=2)` and `NCCL_P2P_DISABLE=1` in the environment: this host advertises GPU peer-to-peer but hangs on it.

## Checking scores

```python
from beliefwm.data.catalog import get_dataset
from beliefwm.data.load.scores import load_scores
from beliefwm.labeling.agreement import compare_all
from beliefwm.labeling.gold import evaluate, read_gold

spec = get_dataset("texasgun")
scores = load_scores(spec.scores_dir())                 # {"glm4-9b": array, ...}
pairs = compare_all(scores)                              # Pearson, Spearman, sign agreement, kappa

gold = [item for item in read_gold(spec.gold_path()) if item.stratum == "random"]
result = evaluate([item.rating for item in gold], scores["qwen3-8b"][[item.row for item in gold]])
result.spearman, result.sign_accuracy, result.flip_rate
```

Gold sets have a `random` stratum (a uniform draw: accuracy estimated here is unbiased) and a `hard` stratum (drawn where models disagree most: for error analysis only). The headline metric is Spearman correlation, which needs no neutral threshold; sign accuracy and kappa use one fixed deadband for every prompt. `bootstrap_ci` and `paired_bootstrap` give 95% intervals.

## News reactions

`news_reaction` reduces each news article to two numbers: the expected **direction** of opinion change about a subject (−3 to +3) and the **attention** it would get (1 to 5). Only articles mentioning the subject are rated.

```python
from beliefwm.data.catalog import get_dataset
from beliefwm.data.load.news import read_news_chunks
from beliefwm.labeling.news_reaction import join_articles, mentions, rate_articles
from beliefwm.labeling.scorer import EngineConfig, load_tokenizer, start_engine

spec = get_dataset("uk_liz_truss")
articles = [a for a in join_articles(read_news_chunks(spec.news_chunks_path())) if mentions(a, ["truss"])]
engine = start_engine("Qwen/Qwen3-8B", EngineConfig(max_model_len=2048, enforce_eager=True))
reactions = rate_articles(engine, load_tokenizer("Qwen/Qwen3-8B"), articles, subject="Liz Truss")
```

## Checked against the old code

- Prompts: identical, character for character, for every topic × variant × test post, rendered with each of the four models' real tokenizers (384 prompts).
- Scores from log-probabilities: identical up to float32 precision on 2,000 random cases (largest difference 9e-7).
- The gold evaluation reproduces the stored ruwar results for all 30 model × prompt cells.
- A live run (Qwen3-8B and GLM-4-9B in fp8 on 2,000 texasgun posts) correlates 0.99 with the stored bf16 scores. An exact bf16 rerun is still to be done when a full GPU is free.

## Not here

The old transformers backend (no stored score used it), models without stored scores, the two US topics, and the plotting code.
