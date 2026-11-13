"""Given a new tweet, whose retweets will it get?

A user's prior is the mean external score (an LLM stance, say) of what they
retweeted before a cut. A tweet's audience is the mean prior of the users who
retweet it. For tweets posted after the cut, the audience is predicted from
tweets posted before it, by the tweet's position on the map (text only), by the
tweet's own score, or by the audiences the same author had before.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray


def user_prior(
    event_user: NDArray[np.int64],
    event_item: NDArray[np.int64],
    item_score: NDArray[np.float64],
    num_users: int,
    *,
    min_scored: int = 3,
) -> NDArray[np.float64]:
    """Mean score of each user's items; NaN below ``min_scored`` scored items.

    Args:
        event_user: User of every endorsement.
        event_item: Item of every endorsement.
        item_score: Score of every item, NaN when it has none.
        num_users: Number of users.
        min_scored: Scored items a user needs to get a prior.
    """
    scored = np.isfinite(item_score[event_item])
    count = np.bincount(event_user[scored], minlength=num_users)
    total = np.bincount(
        event_user[scored], weights=item_score[event_item[scored]], minlength=num_users
    )
    return np.where(count >= min_scored, total / np.maximum(count, 1), np.nan)


def audience_mean(
    event_user: NDArray[np.int64],
    event_item: NDArray[np.int64],
    prior: NDArray[np.float64],
    num_items: int,
    *,
    min_users: int = 5,
) -> NDArray[np.float64]:
    """Mean prior of each item's endorsers; NaN below ``min_users`` endorsers with a prior.

    Args:
        event_user: User of every endorsement.
        event_item: Item of every endorsement.
        prior: Prior of every user, NaN when unknown.
        num_items: Number of items.
        min_users: Endorsers with a prior an item needs.
    """
    known = np.isfinite(prior[event_user])
    count = np.bincount(event_item[known], minlength=num_items)
    total = np.bincount(event_item[known], weights=prior[event_user[known]], minlength=num_items)
    return np.where(count >= min_users, total / np.maximum(count, 1), np.nan)


def neighbour_readout(
    train_points: NDArray[np.float64],
    train_values: NDArray[np.float64],
    test_points: NDArray[np.float64],
    *,
    neighbours: int = 30,
) -> NDArray[np.float64]:
    """Mean value of each test point's nearest training points (standardised coordinates).

    Args:
        train_points: (train, dim) positions with known values.
        train_values: (train,) values.
        test_points: (test, dim) positions to predict.
        neighbours: Number of neighbours averaged.
    """
    centre, spread = train_points.mean(axis=0), train_points.std(axis=0) + 1e-9
    known = torch.from_numpy((train_points - centre) / spread)
    values = torch.from_numpy(train_values)
    asked = torch.from_numpy((test_points - centre) / spread)
    k = min(neighbours, known.shape[0])
    chunks = [
        values[torch.cdist(part, known).topk(k, largest=False).indices].mean(dim=1)
        for part in torch.split(asked, 2048)
    ]
    predicted: NDArray[np.float64] = torch.cat(chunks).numpy()
    return predicted


def author_history(
    item_author: NDArray[np.int64], audience: NDArray[np.float64], earlier: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """For every item, the mean audience of its author's earlier items; NaN if there is none.

    Args:
        item_author: Author of every item (negative when unknown).
        audience: Audience of every item, NaN when unknown.
        earlier: Items whose audiences may be used.
    """
    usable = earlier & np.isfinite(audience) & (item_author >= 0)
    size = int(item_author.max()) + 1
    count = np.bincount(item_author[usable], minlength=size)
    total = np.bincount(item_author[usable], weights=audience[usable], minlength=size)
    author = np.clip(item_author, 0, None)
    known = (item_author >= 0) & (count[author] > 0)
    return np.where(known, total[author] / np.maximum(count[author], 1), np.nan)
