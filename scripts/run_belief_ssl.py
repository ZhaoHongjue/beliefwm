"""Person losses without prototypes on one corpus: train an encoder, score its beliefs.

The same two halves of a user's retweets as BeliefWMv6, with another loss
(``--loss``): ``infonce``, ``jepa``, ``reg`` (invariance + RDMReg or SIGReg),
and as references ``v6`` (the person loss of BeliefWMv6, no dynamics) and
``pca`` (nothing learned from people). Every score is read from the beliefs;
no prototypes are fitted.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from run_belief_wm_v6 import topics
from torch import Tensor
from torch.nn import functional

from beliefwm.reactions.sampling import EndorsementSampler
from beliefwm.v6.data import PERIODS, Corpus, load_corpus
from beliefwm.v6.evaluate import ridge_r2, user_table
from beliefwm.v6.fit import FitConfig, fit
from beliefwm.v6.model import V6Config, segment_mean
from beliefwm.v6.selfsup import LOSSES, REGULARISERS, SelfSupConfig, fit_person

Encode = Callable[[Tensor], Tensor]


def pca_encoder(corpus: Corpus, cut: int, width: int) -> Encode:
    """The leading principal directions of the training events' item embeddings."""
    items = np.unique(corpus.event_item[: int(corpus.window_events[cut])])
    chosen = np.random.default_rng(0).choice(items, min(items.size, 200_000), replace=False)
    points = corpus.embeddings[torch.from_numpy(chosen).to(corpus.embeddings.device)].float()
    centre = points.mean(0)
    _, _, basis = torch.pca_lowrank(points - centre, q=width, center=False, niter=4)
    return lambda embeddings: (embeddings - centre) @ basis


def effective_rank(points: Tensor) -> float:
    """Exponential of the entropy of the covariance spectrum of ``(N, D)`` points."""
    spectrum = torch.linalg.eigvalsh(torch.cov(points.double().T)).clamp_min(0)
    share = spectrum / spectrum.sum().clamp_min(1e-12)
    share = share[share > 0]
    return float(torch.exp(-(share * share.log()).sum()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(PERIODS), default="uk_liz_truss")
    parser.add_argument("--cut", type=int, default=None)
    parser.add_argument("--until", type=int, default=None)
    parser.add_argument("--fold", type=int, default=None, help="expanding fold 0..4")
    parser.add_argument("--untimed", action="store_true")
    parser.add_argument("--skip-days", type=int, default=0)
    parser.add_argument("--hours", type=int, default=3)
    parser.add_argument("--loss", choices=[*LOSSES, "v6", "pca"], default="reg")
    parser.add_argument("--reg", choices=REGULARISERS, default="rdmreg")
    parser.add_argument("--reg-weight", type=float, default=1.0)
    parser.add_argument("--rectify", choices=["auto", "yes", "no"], default="auto")
    parser.add_argument("--shape", type=float, default=1.0)
    parser.add_argument("--mean-shift", type=float, default=0.0)
    parser.add_argument("--slices", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--belief-dim", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=0)
    parser.add_argument("--input-scale", type=float, default=0.0, help="0: sqrt(input_dim)")
    parser.add_argument("--projector", type=int, default=0, help="hidden width; 0: none")
    parser.add_argument("--batch-users", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--set-size", type=int, default=16)
    parser.add_argument("--min-items", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    start, total_days = PERIODS[args.dataset]
    start, total_days = start + 86400.0 * args.skip_days, total_days - args.skip_days
    if args.fold is not None:
        edges = np.linspace(total_days / 2, total_days, 6).round().astype(int)
        args.cut, args.until = int(edges[args.fold]), int(edges[args.fold + 1])
    elif args.cut is None:
        args.cut = round(0.7 * total_days)
    corpus = load_corpus(
        Path("outputs/reactions") / args.dataset,
        start=start,
        center_before_day=args.cut,
        hours=args.hours,
        untimed=args.untimed,
        device=args.device,
    )
    device = corpus.embeddings.device
    cut = args.cut * corpus.per_day
    end = corpus.num_windows if args.until is None else args.until * corpus.per_day

    rectified = False
    if args.loss == "pca":
        encode = pca_encoder(corpus, cut, args.belief_dim)
    elif args.loss == "v6":
        floor = max(30, 200 * args.hours // 24)
        v6 = fit(
            corpus,
            cut,
            V6Config(
                input_dim=corpus.embeddings.shape[1],
                belief_dim=args.belief_dim,
                prototypes=8,
                hidden=args.hidden,
            ),
            FitConfig(
                steps=args.steps,
                dynamics_weight=0.0,
                min_users=floor,
                seed=args.seed,
                set_size=args.set_size,
                min_items=args.min_items,
            ),
        )
        encode = v6.beliefs
    else:
        config = SelfSupConfig(
            input_dim=corpus.embeddings.shape[1],
            belief_dim=args.belief_dim,
            hidden=args.hidden,
            input_scale=args.input_scale,
            projector_hidden=args.projector,
            batch_users=args.batch_users,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            loss=args.loss,
            regulariser=args.reg,
            reg_weight=args.reg_weight,
            rectify=None if args.rectify == "auto" else args.rectify == "yes",
            temperature=args.temperature,
            momentum=args.momentum,
            shape=args.shape,
            mean_shift=args.mean_shift,
            num_slices=args.slices,
            steps=args.steps,
            set_size=args.set_size,
            min_items=args.min_items,
            seed=args.seed,
        )
        person = fit_person(corpus, cut, config)
        encode, rectified = person.raw, config.rectified

    def finish(pooled: Tensor) -> Tensor:
        return functional.relu(pooled) if rectified else pooled

    out: dict[str, float | str] = {"tag": args.tag}
    with torch.no_grad():
        raw = torch.cat(
            [
                encode(corpus.embeddings[low : low + 65536].float())
                for low in range(0, corpus.embeddings.shape[0], 65536)
            ]
        )
        slot = torch.from_numpy(corpus.event_slot).to(device)
        event_item = torch.from_numpy(corpus.event_item).to(device)
        slots = finish(segment_mean(raw[event_item], slot, corpus.slot_user.shape[0]))
        items = finish(raw)

        # --- user stance from the mean belief, before and after the cut (as run_belief_wm_v6)
        slot_unit = functional.normalize(slots, dim=1).double().cpu().numpy()
        for name, period in (("pre", (0, cut)), ("post", (cut, end))):
            _, features, stance = user_table(corpus, slot_unit, period)
            out[f"user_r2_{name}"] = ridge_r2(features, stance)
            out[f"users_{name}"] = float(stance.size)

        # --- two halves of a user against halves of two users (training period)
        seen = corpus.retweet_window < cut
        sampler = EndorsementSampler(
            corpus.retweet_user[seen],
            corpus.retweet_item[seen],
            num_users=corpus.num_users,
            min_items=args.min_items,
            seed=123,
        )
        a, b = sampler.sample(8192, args.set_size)
        half_a = finish(raw[torch.from_numpy(a).to(device)].mean(1))
        half_b = finish(raw[torch.from_numpy(b).to(device)].mean(1))
        unit_a, unit_b = functional.normalize(half_a, dim=1), functional.normalize(half_b, dim=1)
        alike = unit_a @ unit_b.T
        out["half_cosine_same"] = float(alike.diagonal().mean())
        out["half_cosine_other"] = float(
            (alike.sum() - alike.diagonal().sum()) / (alike.numel() - alike.shape[0])
        )
        out["half_match_top1"] = float(
            (alike.argmax(1) == torch.arange(alike.shape[0], device=device)).float().mean()
        )
        # --- is the space used? spread, rank and zeros of the users' beliefs
        out["effective_rank"] = effective_rank(half_a)
        out["coordinate_std"] = float(half_a.std(0).mean())
        out["zero_share"] = float((half_a == 0).float().mean())

        # --- items one user retweets against items of two users, seen and unseen days
        unit = functional.normalize(items, dim=1)
        draws = np.random.default_rng(321)
        for name, period in (("pre", (0, cut)), ("post", (cut, end))):
            inside = (corpus.retweet_window >= period[0]) & (corpus.retweet_window < period[1])
            order = np.argsort(corpus.retweet_user[inside], kind="stable")
            who, what = corpus.retweet_user[inside][order], corpus.retweet_item[inside][order]
            first = np.searchsorted(who, who)
            size = np.searchsorted(who, who, side="right") - first
            picked = draws.choice(np.flatnonzero(size >= 2), 200_000)
            mate = (
                first[picked]
                + (picked - first[picked] + draws.integers(1, size[picked])) % size[picked]
            )
            other = draws.integers(0, who.size, picked.size)
            mine = unit[torch.from_numpy(what[picked]).to(device)]
            same = (mine * unit[torch.from_numpy(what[mate]).to(device)]).sum(1).mean()
            apart = (mine * unit[torch.from_numpy(what[other]).to(device)]).sum(1).mean()
            out[f"same_user_gap_{name}"] = float(same - apart)

        # --- topic or stance? item level, against 30 k-means clusters of the raw text embeddings
        used = np.unique(corpus.event_item)
        topic = topics(corpus, 30, Path(f"outputs/v6/topics30_{args.dataset}.npy"))
        points = unit[torch.from_numpy(used).to(device)].double().cpu().numpy()
        label = topic[used]
        centred = points - points.mean(0)
        between = sum(
            (label == k).sum() * (centred[label == k].mean(0) ** 2).sum() for k in np.unique(label)
        )
        out["topic_share_of_belief"] = float(between / (centred**2).sum())
        scored = np.flatnonzero(~np.isnan(corpus.stance[used]))
        scored = np.random.default_rng(0).permutation(scored)[:200_000]
        stance = corpus.stance[used][scored].astype(np.float64)
        out["item_stance_r2"] = ridge_r2(points[scored], stance)
        inside_topic = stance.copy()
        for k in np.unique(label[scored]):
            inside_topic[label[scored] == k] -= inside_topic[label[scored] == k].mean()
        out["item_stance_r2_within_topic"] = ridge_r2(points[scored], inside_topic)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
