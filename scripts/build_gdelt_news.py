"""Turn the GDELT articles of scripts/fetch_gdelt_gkg.py into a news table with title embeddings.

Keeps UK outlets (every outlet with ``--all-outlets``, for a download that was
already limited to chosen outlets), merges articles with the same title (a wire story printed by
many local papers: the first time is kept and the copies are counted), and
embeds the titles with the language model of the items (same recipe).

    uv run python scripts/build_gdelt_news.py datasets/gdelt/raw/uk2022_articles \
        outputs/reactions/uk_liz_truss/news_gdelt
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

NAME = "Qwen/Qwen3-Embedding-0.6B"
# National UK outlets on a generic domain; every ``.uk`` domain is kept as well.
UK = {
    "theguardian.com", "bbc.com", "ft.com", "independent.co.uk", "news.sky.com", "sky.com",
    "itv.com", "inews.co.uk", "cityam.com", "newstatesman.com", "politicshome.com",
    "thenational.scot", "scotsman.com", "heraldscotland.com", "thetimes.com", "politico.eu",
    "standard.co.uk", "huffingtonpost.co.uk", "lbc.co.uk", "conservativehome.com", "labourlist.org",
    "theweek.com", "express.co.uk", "channel4.com", "belfasttelegraph.co.uk", "irishnews.com",
}  # fmt: skip
_WORDS = re.compile(r"[^a-z0-9]+")


def main() -> None:
    every = "--all-outlets" in sys.argv
    places = [value for value in sys.argv[1:] if value != "--all-outlets"]
    source, out = Path(places[0]), Path(places[1])
    device = places[2] if len(places) > 2 else "cuda"
    first: dict[str, dict[str, object]] = {}
    total = kept = 0
    for path in sorted(source.glob("*.jsonl")):
        for line in path.open():
            row = json.loads(line)
            total += 1
            domain = row["domain"]
            local = every or domain.endswith(".uk") or domain in UK
            if not local or len(row["title"]) < 15:
                continue
            kept += 1
            key = _WORDS.sub(" ", row["title"].lower()).strip()
            if key in first:
                first[key]["copies"] += 1  # type: ignore[operator]
                first[key]["tones"].append(row["tone"])  # type: ignore[union-attr]
            else:
                first[key] = row | {"copies": 1, "tones": [row["tone"]]}
    rows = sorted(first.values(), key=lambda row: str(row["time"]))
    print(f"{total} articles, {kept} from the kept outlets, {len(rows)} distinct titles")
    stamp = np.array(
        [
            datetime.strptime(str(row["time"]), "%Y%m%d%H%M%S").replace(tzinfo=UTC).timestamp()
            for row in rows
        ]
    )
    tone = np.array(
        [np.mean([t for t in row["tones"] if t is not None] or [np.nan]) for row in rows]  # type: ignore[union-attr]
    )
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "time.npy", stamp)
    np.save(out / "tone.npy", tone)
    np.save(out / "copies.npy", np.array([row["copies"] for row in rows], dtype=np.int64))
    with (out / "rows.jsonl").open("w") as handle:
        for row in rows:
            keep = ("time", "domain", "url", "title", "people", "copies")
            handle.write(json.dumps({key: row[key] for key in keep}) + "\n")

    tokenizer = AutoTokenizer.from_pretrained(NAME, padding_side="left")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(NAME, dtype=dtype).to(device).eval()
    titles = [str(row["title"]) for row in rows]
    parts = []
    with torch.no_grad():
        for low in range(0, len(titles), 128):
            batch = tokenizer(
                titles[low : low + 128],
                padding=True,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            ).to(device)
            state = model(**batch).last_hidden_state[:, -1].float()
            parts.append(torch.nn.functional.normalize(state, dim=1).half().cpu())
    np.save(out / "emb_Qwen3-Embedding-0.6B.npy", torch.cat(parts).numpy())
    print("embedded", len(titles))


if __name__ == "__main__":
    main()
