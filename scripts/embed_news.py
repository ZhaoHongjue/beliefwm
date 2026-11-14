"""Embed a corpus' news articles with the language model the items were embedded with.

Same recipe as the items: Qwen/Qwen3-Embedding-0.6B, no instruction, the last
token's state, at most 160 tokens, unit length (it reproduces the stored item
embeddings to a cosine of 1.000).

    uv run python scripts/embed_news.py outputs/reactions/uk_liz_truss
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

NAME = "Qwen/Qwen3-Embedding-0.6B"


def main() -> None:
    directory = Path(sys.argv[1]) / "news"
    texts = [json.loads(line) for line in (directory / "texts.jsonl").open()]
    tokenizer = AutoTokenizer.from_pretrained(NAME, padding_side="left")
    model = AutoModel.from_pretrained(NAME, dtype=torch.float16).cuda().eval()
    rows = []
    with torch.no_grad():
        for low in range(0, len(texts), 64):
            batch = tokenizer(
                texts[low : low + 64],
                padding=True,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            ).to("cuda")
            state = model(**batch).last_hidden_state[:, -1].float()
            rows.append(torch.nn.functional.normalize(state, dim=1).half().cpu())
    np.save(directory / "emb_Qwen3-Embedding-0.6B.npy", torch.cat(rows).numpy())
    print(len(texts), "articles embedded")


if __name__ == "__main__":
    main()
