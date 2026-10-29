# `beliefwm.data` — the datasets

Which datasets exist, where their files are, how each was built from raw downloads, and how experiments read them.

```
data/
├── catalog.py       the seven datasets, their paths and build recipes   ← start here
├── jsonl.py         reading and writing JSON Lines
├── build/           raw downloads → processed posts and news inputs
│   ├── cleaning.py    every cleaning rule
│   ├── incas.py       INCAS records        → texasgun, ruwar
│   ├── twitter.py     COLING'25 tweets     → uk_liz_truss, russophobia
│   ├── reddit.py      Arctic Shift Reddit  → ukpolitics, ukpolitics2019, unitedkingdom
│   ├── news.py        COLING'25 news chunks, GDELT daily volume
│   └── rebuild.py     replay a dataset's recipe end to end
└── load/            reading a dataset for experiments
    ├── posts.py       cleaned posts
    ├── embeddings.py  post embeddings
    ├── scores.py      LLM stance scores
    ├── news.py        news chunks and reaction signals
    └── windows.py     fixed-width time windows
```

## Layout of a dataset

Every dataset sits in `datasets/<name>/`:

```
raw/         source downloads (often symlinks to shared storage)
processed/   <stem>.jsonl                      cleaned posts, one per line
embeddings/  <stem>/                           sentence embeddings
scores/      <stem>/<topic>/<model>/merged/    LLM stance scores
             <stem>/<topic>/gold/gold.jsonl    hand labels (texasgun, ruwar)
news/        news chunks and reaction signals  (news datasets only)
```

**Row alignment is the one rule that must never break.** Row `i` of the processed file is row `i` of the embedding store and of every score store. That is why reading a processed file raises on a malformed line instead of skipping it: a skipped line would shift every later post out of line with its embedding and scores.

## The catalog

Ask the catalog for paths instead of writing them by hand:

```python
from beliefwm.data.catalog import DATASETS, get_dataset

spec = get_dataset("ukpolitics")
spec.posts_path()         # datasets/ukpolitics/processed/ukpolitics_sample33.jsonl
spec.embeddings_dir()     # datasets/ukpolitics/embeddings/ukpolitics_sample33
spec.scores_dir()         # datasets/ukpolitics/scores/ukpolitics_sample33/liz_truss
spec.topic, spec.role     # ("liz_truss", "news_effect")
spec.news_feed("gdelt_share").path
[s.name for s in DATASETS]
```

Each `DatasetSpec` also records its *recipe* — the raw inputs, the date range, the active-author threshold or the sampling rate — so the processed files can be rebuilt.

| Dataset | Source | Posts | Topic | Role |
|---|---|---|---|---|
| `texasgun` | INCAS Twitter | 384,606 | `gun_control` | development |
| `ruwar` | INCAS Twitter | 9,723,487 | `russia_ukraine` | confirmation |
| `uk_liz_truss` | COLING'25 Twitter | 193,351 | `liz_truss` | news effect |
| `ukpolitics` | r/ukpolitics, 1 in 3 | 400,065 | `liz_truss` | news effect |
| `ukpolitics2019` | r/ukpolitics 2019, 1 in 10 | 377,566 | `brexit_2019` | news effect |
| `russophobia` | COLING'25 Twitter | 189,049 | `russia_ukraine` | negative control |
| `unitedkingdom` | r/unitedkingdom, 1 in 3 | 321,451 | `liz_truss` | negative control |

News feeds (`*_reactions.jsonl`, one row per article or per day): `coling` (LLM-rated COLING'25 articles), `gdelt_share` and `gdelt_count` (GDELT UK coverage per day). The three UK 2022 datasets share the same feed files.

## Loading

```python
from itertools import islice

from beliefwm.data.catalog import DATASETS_ROOT, get_dataset
from beliefwm.data.load.embeddings import EmbeddingStore
from beliefwm.data.load.news import read_reactions
from beliefwm.data.load.posts import read_posts
from beliefwm.data.load.scores import load_scores

spec = get_dataset("uk_liz_truss")
posts = list(islice(read_posts(spec.posts_path()), 3))       # Post(time, userid, text)

store = EmbeddingStore.load(spec.embeddings_dir())           # embeddings are memory-mapped
days = store.windows("1d")                                   # WindowSlice(index, start, end, rows)
vectors = store.rows(days[0].rows)                           # only these rows are read

scores = load_scores(spec.scores_dir(), expected_rows=store.count)  # {"qwen3-8b": array, ...}
news = read_reactions(DATASETS_ROOT / spec.news_feed("coling").path)
```

## Building

The processed files already exist; rebuilding is for checking or changing them. Rebuild into a separate place and compare before replacing anything in `datasets/`:

```python
from pathlib import Path

from beliefwm.data.build.rebuild import rebuild_gdelt_feed, rebuild_news_chunks, rebuild_posts
from beliefwm.data.catalog import get_dataset

spec = get_dataset("texasgun")
rebuild_posts(spec, Path("/tmp/texasgun.jsonl"))
```

Two cleaning rules exist, both in `build/cleaning.py`:

- **`StandardCleaning`** (INCAS, COLING'25 Twitter): unescape HTML, NFKC-normalise, drop the retweet prefix and URLs, collapse whitespace, then drop posts under **five** words.
- **`RedditCleaning`** (Arctic Shift): keep the comment as written, stripped and cut at 2000 characters; drop deleted or removed bodies, `AutoModerator`, and bodies under three characters.

The INCAS and Twitter datasets then keep only authors with at least five posts; the Reddit datasets keep a deterministic one-in-`k` sample chosen by the MD5 hash of the comment id.

**Checked:** rebuilding every dataset and news file from its raw files reproduces the existing files row for row — byte for byte, except that the Reddit files were originally written with `\u` escapes for non-ASCII characters.

## Not here

- Downloading (Arctic Shift, GDELT, exporting the COLING'25 pickles with pandas) — one-off jobs for `scripts/`.
- Computing embeddings — every dataset's embeddings already exist.
- Scoring posts with an LLM — that is [`labeling`](../labeling/README.md).
