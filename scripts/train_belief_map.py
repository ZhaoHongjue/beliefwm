"""Train a belief map on a corpus' reaction tables and language-model embeddings.

    uv run python scripts/train_belief_map.py \
        --tables outputs/reactions/uk_liz_truss \
        --embeddings outputs/reactions/uk_liz_truss/emb_Qwen3-Embedding-0.6B.npy \
        --out outputs/reactions/uk_liz_truss/belief_map

Only retweets of English items are used, as in the experiments: a retweet is the
clean endorsement, and a user's own replies are mostly chatter.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from beliefwm.reactions.belief_map import BeliefMapConfig, user_beliefs
from beliefwm.reactions.fit import FitConfig, fit_belief_map, prepare_embeddings
from beliefwm.reactions.sampling import EndorsementSampler
from beliefwm.reactions.tables import RETWEET, RETWEET_UNTIMED, ReactionTables

logger = logging.getLogger("train_belief_map")


def main() -> int:
    """Train the map, then write it with every item's and every user's position."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True, help="(items, dim) .npy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--language", default="en", help="keep items in this language; '' keeps all"
    )
    parser.add_argument(
        "--until", type=float, default=None, help="train on events before this time"
    )
    parser.add_argument("--belief-dim", type=int, default=2)
    parser.add_argument("--prototypes", type=int, default=32)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    tables = ReactionTables.load(args.tables)
    raw = torch.from_numpy(np.load(args.embeddings).astype(np.float32))
    if raw.shape[0] != tables.num_items:
        logger.error("%d embeddings for %d items", raw.shape[0], tables.num_items)
        return 1
    in_language = np.ones(tables.num_items, dtype=np.bool_)
    if args.language:
        in_language = tables.item_language == args.language
    center = raw[torch.from_numpy(in_language)].mean(dim=0)
    embeddings = prepare_embeddings(raw, center)
    retweets = (
        np.isin(tables.event_kind, (RETWEET, RETWEET_UNTIMED)) & in_language[tables.event_item]
    )
    training = retweets if args.until is None else retweets & (tables.event_time < args.until)
    sampler = EndorsementSampler(
        tables.event_user[training],
        tables.event_item[training],
        num_users=tables.num_users,
        seed=args.seed,
    )
    logger.info("%d users with enough retweets, %d retweets", sampler.users.size, training.sum())
    config = BeliefMapConfig(
        input_dim=raw.shape[1], belief_dim=args.belief_dim, prototypes=args.prototypes
    )
    fit = FitConfig(steps=args.steps, seed=args.seed, device=args.device)
    model = fit_belief_map(embeddings, sampler, config, fit)
    with torch.no_grad():
        starts = range(0, embeddings.shape[0], 65536)
        items = torch.cat([model.encode(embeddings[start : start + 65536]) for start in starts])
        users, counts = user_beliefs(
            items,
            torch.from_numpy(tables.event_user[retweets]),
            torch.from_numpy(tables.event_item[retweets]),
            tables.num_users,
        )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "config": asdict(config), "center": center},
        args.out / "belief_map.pt",
    )
    np.savez(
        args.out / "positions.npz",
        items=items.numpy(),
        users=users.numpy(),
        user_retweets=counts.numpy(),
    )
    logger.info("Wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
