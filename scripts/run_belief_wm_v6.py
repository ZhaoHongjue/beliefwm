"""Development runner of BeliefWMv6 on one corpus: train once, print every score."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from beliefwm.v6.data import PERIODS, Corpus, load_corpus
from beliefwm.v6.evaluate import (
    eta_squared,
    forecast,
    forecast_days,
    forecast_z,
    graph_embedding,
    kl_rows,
    mmd_rows,
    mutual_information,
    news_composition,
    news_tilt,
    read,
    ridge_r2,
    sliced_wasserstein_rows,
    user_table,
)
from beliefwm.v6.fit import FitConfig, fit
from beliefwm.v6.model import V6Config
from beliefwm.v6.stance import BINS, stance_bins


def topics(corpus: Corpus, count: int, path: Path) -> np.ndarray:
    """k-means clusters of the raw text embeddings: what the text is about."""
    if path.exists():
        return np.load(path)
    generator = torch.Generator().manual_seed(0)
    emb = corpus.embeddings
    centers = emb[torch.randperm(emb.shape[0], generator=generator)[:count].to(emb.device)].float()
    for _ in range(30):
        label = torch.cat(
            [
                (emb[low : low + 65536].float() @ centers.T).argmax(1)
                for low in range(0, emb.shape[0], 65536)
            ]
        )
        total = torch.zeros_like(centers).index_add_(0, label, emb.float())
        centers = torch.nn.functional.normalize(total, dim=1)
    out = label.cpu().numpy()
    np.save(path, out)
    return out


def pca_model(corpus: Corpus, config: V6Config, cut: int, seed: int):
    """A model whose encoder is the PCA of the training events' embeddings and whose prototypes are
    k-means centres of the training user-days: text alone, nothing learned from people."""
    from beliefwm.v6.model import BeliefWMv6, segment_mean

    model = BeliefWMv6(config).to(corpus.embeddings.device)
    # Slot means of a random 100,000 training slots: enough for 16 components, and it fits a GPU.
    device = corpus.embeddings.device
    count = int(corpus.window_slots[cut])
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(count, generator=generator)[:100_000].sort().values.numpy()
    rank = np.full(count, -1)
    rank[chosen] = np.arange(chosen.size)
    last = int(corpus.window_events[cut])
    keep = rank[corpus.event_slot[:last]] >= 0
    items = torch.from_numpy(corpus.event_item[:last][keep]).to(device)
    slot = torch.from_numpy(rank[corpus.event_slot[:last][keep]]).to(device)
    slots = segment_mean(corpus.embeddings[items].float(), slot, chosen.size)
    slots = slots - slots.mean(0)
    _, _, basis = torch.pca_lowrank(slots, q=config.belief_dim, center=False, niter=4)
    with torch.no_grad():
        model.encoder.weight.copy_(basis.T)
        model.prototypes.copy_(kmeans(slots @ basis, config.prototypes, generator))
        model.slow_encoder.load_state_dict(model.encoder.state_dict())
    return model


def kmeans(points: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    """``(count, D)`` spherical k-means centres of ``points``."""
    beliefs = torch.nn.functional.normalize(points, dim=1)
    chosen = torch.randperm(beliefs.shape[0], generator=generator)[:count]
    centers = beliefs[chosen.to(beliefs.device)]
    for _ in range(50):
        label = (beliefs @ centers.T).argmax(1)
        centers = torch.nn.functional.normalize(
            torch.zeros_like(centers).index_add_(0, label, beliefs), dim=1
        )
    return centers


def v1_model(corpus: Corpus, config: V6Config, cut: int, floor: int, seed: int):
    """BeliefWMv1 trained on the same windows, shaped as a BeliefWMv6 for the same scores.

    The method is BeliefWMv1's own (a crowd of user beliefs pushed forward by its
    density predictor; sliced Wasserstein, anti-collapse and user-consistency
    losses; its training recipe), with a linear encoder (``Linear -> ReLU``) on
    this corpus' embeddings and a user's posts and retweets of a window as their
    posts. For the scores it gets prototypes after training: k-means centres of
    the training user-windows.

    Returns:
        The BeliefWMv6-shaped model (BeliefWMv1's encoder, k-means prototypes, an
        untrained composition predictor) and the BeliefWMv1 itself.
    """
    from beliefwm.model.batch import TransitionBatch, WindowBatch
    from beliefwm.model.belief_wm_v1 import BeliefWMv1, LossRandomness
    from beliefwm.model.config import BeliefWMv1Config
    from beliefwm.module.encoder import EncoderConfig
    from beliefwm.train.config import TrainConfig
    from beliefwm.v6.fit import run_inputs
    from beliefwm.v6.model import BeliefWMv6, segment_mean

    device = corpus.embeddings.device
    recipe = TrainConfig(seed=seed)
    torch.manual_seed(seed)
    v1 = BeliefWMv1(
        BeliefWMv1Config(
            encoder=EncoderConfig(
                input_dim=config.input_dim, hidden=0, belief_dim=config.belief_dim
            )
        )
    ).to(device)
    trusted = corpus.window_users() >= floor
    sources = {
        stride: np.flatnonzero(trusted[: cut - stride] & trusted[stride:cut])
        for stride in set(recipe.stride_mix)
    }

    def windows(starts: np.ndarray) -> WindowBatch:
        items, slot, slot_window = run_inputs(corpus, starts, 1)
        return WindowBatch(corpus.embeddings[items].float(), slot, slot_window, starts.size)

    batches = max(1, -(-sources[1].size // recipe.batch_size))
    optimizer = torch.optim.AdamW(v1.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, recipe.epochs * batches, eta_min=recipe.lr * recipe.min_lr_fraction
    )
    rng = np.random.default_rng(seed)
    randomness = LossRandomness(torch.Generator().manual_seed(seed), np.random.default_rng(seed))
    for step in range(recipe.epochs * batches):
        stride = int(rng.choice(recipe.stride_mix))
        size = min(recipe.batch_size, sources[stride].size)
        starts = np.sort(rng.choice(sources[stride], size=size, replace=False))
        terms = v1.loss(
            TransitionBatch(windows(starts), windows(starts + stride), stride), randomness
        )
        optimizer.zero_grad()
        terms.total.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(v1.parameters(), recipe.grad_clip)
        optimizer.step()
        schedule.step()
        if step % 200 == 0:
            logging.info("v1 step %d/%d %s", step, recipe.epochs * batches, terms.values())
    v1.eval()

    model = BeliefWMv6(config).to(device)
    model.encoder = v1.encoder
    model.slow_encoder = copy.deepcopy(v1.encoder)
    count = int(corpus.window_slots[cut])
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(count, generator=generator)[:100_000].sort().values.numpy()
    rank = np.full(count, -1)
    rank[chosen] = np.arange(chosen.size)
    last = int(corpus.window_events[cut])
    keep = rank[corpus.event_slot[:last]] >= 0
    with torch.no_grad():
        items = torch.from_numpy(corpus.event_item[:last][keep]).to(device)
        slot = torch.from_numpy(rank[corpus.event_slot[:last][keep]]).to(device)
        slots = segment_mean(v1.encoder(corpus.embeddings[items].float()), slot, chosen.size)
        model.prototypes.copy_(kmeans(slots, config.prototypes, generator))
    return model, v1


@torch.no_grad()
def v1_forecasts(v1, model, corpus: Corpus, slot_beliefs: torch.Tensor, floor: int, profile):
    """BeliefWMv1's own forecasts, read as compositions on the prototypes.

    Returns:
        ``(T - 1, K)`` the pushed crowd of every window, and ``(days - 1, K)``
        each whole next day: the last window of a day with ``floor`` users is
        pushed through the next day, whose windows are weighted by ``profile``.
        Rows without a source keep NaN.
    """
    from beliefwm.module.measure import Measure

    users = corpus.window_users()
    per_day, total = corpus.per_day, corpus.num_windows
    generator = torch.Generator().manual_seed(0)
    weight = torch.as_tensor(profile, device=slot_beliefs.device, dtype=torch.float32)

    def share(crowd: Measure) -> torch.Tensor:
        soft = torch.nn.functional.softmax(model.scores(crowd.points), dim=1)
        return (crowd.weights[:, None] * soft).sum(0)

    def crowd(window: int) -> Measure:
        low, high = corpus.window_slots[window], corpus.window_slots[window + 1]
        return Measure.uniform(slot_beliefs[low:high].float())

    step = np.full((total - 1, model.config.prototypes), np.nan)
    for window in np.flatnonzero(users[:-1] >= floor):
        step[window] = share(v1.step(crowd(int(window)), generator)).double().cpu().numpy()
    day = np.full((total // per_day - 1, model.config.prototypes), np.nan)
    for d in range(total // per_day - 1):
        inside = np.flatnonzero(users[d * per_day : (d + 1) * per_day] >= floor)
        if inside.size == 0:
            continue
        gap = per_day - 1 - int(inside[-1])
        crowds = v1.rollout(crowd(d * per_day + int(inside[-1])), gap + per_day, generator)
        shares = torch.stack([share(later) for later in crowds[gap:]])
        day[d] = (weight[:, None] * shares).sum(0).double().cpu().numpy()
    return step, day


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(PERIODS), default="uk_liz_truss")
    parser.add_argument(
        "--cut", type=int, default=None, help="first test day (default: 70%% of the days)"
    )
    parser.add_argument(
        "--untimed",
        action="store_true",
        help="the person loss also reads retweets without a time, dated by their item",
    )
    parser.add_argument("--skip-days", type=int, default=0, help="drop the corpus' first days")
    parser.add_argument("--until", type=int, default=None, help="first day after the test block")
    parser.add_argument(
        "--fold", type=int, default=None, help="expanding fold 0..4: sets --cut and --until"
    )
    parser.add_argument("--hours", type=int, default=3)
    parser.add_argument("--no-balance", action="store_true")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument(
        "--swav",
        action="store_true",
        help="SwAV's person loss: swapped, no slow encoder (sets --momentum 0)",
    )
    parser.add_argument("--horizons", type=int, default=1)
    parser.add_argument("--gain", choices=["count", "constant", "none", "kalman"], default="kalman")
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--run-length", type=int, default=24)
    parser.add_argument("--burn-in", type=int, default=8)
    parser.add_argument("--encoder-dynamics", action="store_true")
    parser.add_argument(
        "--ordered-halves",
        action="store_true",
        help="person loss: the earlier half of a user's retweets against the later half",
    )
    parser.add_argument(
        "--balance-strength",
        type=float,
        default=1.0,
        help="1: every prototype the same mass (Sinkhorn); below 1 a soft constraint",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--belief-dim", type=int, default=16)
    parser.add_argument("--prototypes", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, default=0)
    parser.add_argument("--person-weight", type=float, default=1.0)
    parser.add_argument("--dynamics-weight", type=float, default=1.0)
    parser.add_argument("--set-size", type=int, default=16)
    parser.add_argument("--min-items", type=int, default=16)
    parser.add_argument(
        "--baseline",
        choices=["", "pca", "v1"],
        default="",
        help="pca: PCA beliefs + k-means prototypes; v1: BeliefWMv1 with a linear encoder",
    )
    parser.add_argument(
        "--news",
        type=Path,
        action="append",
        default=[],
        help="news directory (time.npy, embeddings, optional copies.npy); scores the news tilt",
    )
    parser.add_argument("--tag", default="")
    parser.add_argument("--save", type=Path, default=None)
    parser.add_argument(
        "--dump", type=Path, default=None, help="folder for the daily series of this run"
    )
    args = parser.parse_args()

    start, total_days = PERIODS[args.dataset]
    start, total_days = start + 86400.0 * args.skip_days, total_days - args.skip_days
    if args.fold is not None:
        # the first half trains the first model; the second half is five test blocks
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
    per_day = corpus.per_day
    days = corpus.num_windows
    cut = args.cut * per_day
    users = corpus.window_users()
    floor = max(30, 200 * args.hours // 24)
    steps = np.arange(days - 1)
    trusted = users >= floor
    big = trusted[steps] & trusted[steps + 1]
    train = steps[(steps + 1 < cut) & big]
    end = days if args.until is None else args.until * per_day
    test = steps[(steps >= cut) & (steps + 1 < end) & big]

    config = V6Config(
        input_dim=corpus.embeddings.shape[1],
        belief_dim=args.belief_dim,
        prototypes=args.prototypes,
        temperature=args.temperature,
        hidden=args.hidden,
        balance=not args.no_balance,
        balance_strength=args.balance_strength,
        momentum=0.0 if args.swav else args.momentum,
        swapped=args.swav,
        gain=args.gain,
    )
    settings = FitConfig(
        steps=args.steps,
        person_weight=args.person_weight,
        dynamics_weight=args.dynamics_weight,
        encoder_dynamics=args.encoder_dynamics,
        ordered_halves=args.ordered_halves,
        min_users=floor,
        horizons=args.horizons,
        runs=args.runs,
        run_length=args.run_length,
        burn_in=args.burn_in,
        seed=args.seed,
        set_size=args.set_size,
        min_items=args.min_items,
    )
    v1 = None
    if args.baseline:
        settings = FitConfig(
            steps=args.steps,
            person_weight=0.0,
            min_users=floor,
            seed=args.seed,
            runs=args.runs,
            run_length=args.run_length,
            burn_in=args.burn_in,
        )
        config = V6Config(**(asdict(config) | {"momentum": 0.0}))
        if args.baseline == "v1":
            init, v1 = v1_model(corpus, config, cut, floor, args.seed)
        else:
            init = pca_model(corpus, config, cut, args.seed)
        model = fit(corpus, cut, config, settings, init=init)
    else:
        model = fit(corpus, cut, config, settings)
    reading = read(model, corpus)
    out: dict[str, float | str] = {"tag": args.tag}
    if args.gain == "kalman":
        # the forecast error leaves the scale of the two noises free; the training windows set it
        out["noise_scale"] = model.predictor.set_scale(
            torch.from_numpy(reading.composition[:cut]).float().to(args.device),
            torch.from_numpy(users[:cut].astype(np.float32)).to(args.device),
            floor,
        )

    # --- representation: user stance from mean belief, before and after the cut
    slot_beliefs = torch.nn.functional.normalize(reading.slot_beliefs, dim=1).double().cpu().numpy()
    for name, period in (("pre", (0, cut)), ("post", (cut, end))):
        _, features, stance = user_table(corpus, slot_beliefs, period)
        out[f"user_r2_{name}"] = ridge_r2(features, stance)
        _, soft, _ = user_table(corpus, reading.slot_assignment.double().cpu().numpy(), period)
        out[f"user_r2_proto_{name}"] = ridge_r2(soft, stance)
    # --- the same users placed by the retweet graph of the training period, without text
    from beliefwm.reactions.tables import ReactionTables

    author = ReactionTables.load(Path("outputs/reactions") / args.dataset / "tables").item_author
    seen_retweet = corpus.retweet_window < cut
    graph_user, graph_item = corpus.retweet_user[seen_retweet], corpus.retweet_item[seen_retweet]
    keep, features, stance = user_table(corpus, slot_beliefs, (cut, end))
    _, soft, _ = user_table(corpus, reading.slot_assignment.double().cpu().numpy(), (cut, end))
    for name, column in (("items", graph_item), ("authors", author[graph_item])):
        placed, where = graph_embedding(graph_user, column, args.belief_dim)
        known = np.isin(keep, placed)
        rows = np.searchsorted(placed, keep[known])
        out[f"graph_{name}_r2_post"] = ridge_r2(where[rows], stance[known])
        out["graph_users_share"] = float(known.mean())
        out["user_r2_post_graph_users"] = ridge_r2(features[known], stance[known])
        out["user_r2_proto_post_graph_users"] = ridge_r2(soft[known], stance[known])
        both = np.concatenate([features[known], where[rows]], axis=1)
        out[f"belief_and_graph_{name}_r2_post"] = ridge_r2(both, stance[known])

    entropy = -(reading.slot_assignment * reading.slot_assignment.clamp_min(1e-9).log()).sum(1)
    out["slot_effective_protos"] = float(entropy.exp().mean())
    # do two halves of a user's retweets land on the same prototype?
    from beliefwm.reactions.sampling import EndorsementSampler

    seen = corpus.retweet_window < cut
    sampler = EndorsementSampler(
        corpus.retweet_user[seen],
        corpus.retweet_item[seen],
        num_users=corpus.num_users,
        min_items=args.min_items,
        seed=123,
    )
    a, b = sampler.sample(8192, args.set_size)
    with torch.no_grad():
        pa = model.scores(
            model.beliefs(corpus.embeddings[torch.from_numpy(a).to(args.device)].float()).mean(1)
        ).argmax(1)
        pb = model.scores(
            model.beliefs(corpus.embeddings[torch.from_numpy(b).to(args.device)].float()).mean(1)
        ).argmax(1)
    out["half_agree"] = float((pa == pb).float().mean())
    freq = torch.bincount(pa, minlength=args.prototypes).float() / pa.shape[0]
    out["half_agree_chance"] = float((freq**2).sum())
    out["user_effective_protos"] = float(torch.exp(-(freq[freq > 0] * freq[freq > 0].log()).sum()))
    out["proto_largest_share"] = float(freq.max())
    alike = model.unit_prototypes() @ model.unit_prototypes().T
    out["proto_pairs_alike"] = int((torch.triu(alike, diagonal=1) > 0.9).sum())
    # are the items one user retweets closer than those of two users, on seen and unseen days?
    unit = torch.nn.functional.normalize(reading.item_beliefs.float(), dim=1)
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

        mine = unit[torch.from_numpy(what[picked]).to(unit.device)]
        same = (mine * unit[torch.from_numpy(what[mate]).to(unit.device)]).sum(1).mean()
        apart = (mine * unit[torch.from_numpy(what[other]).to(unit.device)]).sum(1).mean()
        out[f"same_user_gap_{name}"] = float(same - apart)

    # --- prototypes: stance or topic? item level, hard assignment
    item_proto = model.scores(reading.item_beliefs).argmax(1).cpu().numpy()
    used = np.unique(corpus.event_item)
    topic = topics(corpus, 30, Path(f"outputs/v6/topics30_{args.dataset}.npy"))
    scored = used[~np.isnan(corpus.stance[used])]
    out["item_stance_eta2"] = eta_squared(item_proto[scored], corpus.stance[scored])
    out["topic_stance_eta2"] = eta_squared(topic[scored], corpus.stance[scored])
    out["nmi_proto_topic"] = mutual_information(item_proto[used], topic[used])
    week = np.clip(corpus.item_window[used] // (7 * per_day), 0, None)
    out["nmi_proto_week"] = mutual_information(item_proto[used], week)
    out["nmi_topic_week"] = mutual_information(topic[used], week)
    share = np.bincount(item_proto[used], minlength=args.prototypes) / used.size
    out["proto_used"] = float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum()))
    # stance inside topics: variance explained by prototypes after topic fixed effects
    stance_scored = corpus.stance[scored]
    resid = stance_scored.copy()
    for label in np.unique(topic[scored]):
        sel = topic[scored] == label
        resid[sel] -= resid[sel].mean()
    out["item_stance_eta2_within_topic"] = eta_squared(item_proto[scored], resid)

    # --- dynamics in prototype space
    comp = reading.composition
    predicted = forecast(model, comp, users, floor)
    weight = users[:-1] * users[1:] / np.maximum(users[:-1] + users[1:], 1)
    logc = np.log(np.clip(comp, 1e-9, None))
    clr = logc - logc.mean(1, keepdims=True)

    def soft(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    phase = np.arange(days) % per_day
    mean = np.average(clr[train + 1], axis=0, weights=users[train + 1])
    prof = np.stack(
        [
            np.average(
                clr[train + 1][phase[train + 1] == p],
                axis=0,
                weights=users[train + 1][phase[train + 1] == p],
            )
            for p in range(per_day)
        ]
    )
    dev = clr - prof[phase]
    rho = float(
        (dev[train] * dev[train + 1] * weight[train, None]).sum()
        / (dev[train] ** 2 * weight[train, None]).sum()
    )
    forecasts = {
        "persistence": comp[:-1],
        "yesterday": np.concatenate([comp[:per_day], comp[:-per_day]])[1:],
        "mean": np.repeat(soft(mean[None]), days - 1, 0),
        "profile": soft(prof[phase[1:]]),
        "reversion": soft(prof[phase[1:]] + rho * dev[:-1]),
        "model": predicted,
    }
    if v1 is not None:
        # BeliefWMv1's own predictor; where it has no source window it keeps the last composition
        volume = users[:cut].reshape(-1, per_day).sum(0) / users[:cut].sum()
        v1_step, v1_day = v1_forecasts(v1, model, corpus, reading.slot_beliefs, floor, volume)
        forecasts["v1"] = np.where(np.isnan(v1_step), comp[:-1], v1_step)
    for name, fc in forecasts.items():
        out[f"kl_{name}"] = float(
            np.average(kl_rows(comp[test + 1], fc[test]), weights=weight[test])
        )
        out[f"kl_train_{name}"] = float(
            np.average(kl_rows(comp[train + 1], fc[train]), weights=weight[train])
        )
    # --- whole next day, forecast at the end of the day before
    num_days = days // per_day
    day_users = users.reshape(num_days, per_day).sum(1)
    day_comp = (comp.reshape(num_days, per_day, -1) * users.reshape(num_days, per_day, 1)).sum(
        1
    ) / np.maximum(day_users, 1)[:, None]
    dsteps = np.arange(num_days - 1)
    dbig = (day_users[dsteps] >= 200) & (day_users[dsteps + 1] >= 200)
    dtrain = dsteps[(dsteps + 1 < args.cut) & dbig]
    dtest = dsteps[(dsteps >= args.cut) & (dsteps + 1 < end // per_day) & dbig]
    out["test_days"] = float(dtest.size)
    dweight = day_users[:-1] * day_users[1:] / np.maximum(day_users[:-1] + day_users[1:], 1)
    volume_profile = users[:cut].reshape(-1, per_day).sum(0) / users[:cut].sum()
    dlog = np.log(np.clip(day_comp, 1e-9, None))
    dclr = dlog - dlog.mean(1, keepdims=True)
    dmean = np.average(dclr[dtrain + 1], axis=0, weights=day_users[dtrain + 1])
    ddev = dclr - dmean
    drho = float(
        (ddev[dtrain] * ddev[dtrain + 1] * dweight[dtrain, None]).sum()
        / (ddev[dtrain] ** 2 * dweight[dtrain, None]).sum()
    )
    last = comp.reshape(num_days, per_day, -1)[:, -1]
    day_forecasts = {
        "persistence": day_comp[:-1],
        "mean": np.repeat(soft(dmean[None]), num_days - 1, 0),
        "reversion": soft(dmean + drho * ddev[:-1]),
        "last_window": last[:-1],
        "model": forecast_days(model, comp, users, floor, volume_profile),
    }
    if v1 is not None:
        day_forecasts["v1"] = np.where(np.isnan(v1_day), day_comp[:-1], v1_day)
    atoms = model.unit_prototypes().detach().double().cpu().numpy()
    for name, fc in day_forecasts.items():
        out[f"day_kl_{name}"] = float(
            np.average(kl_rows(day_comp[dtest + 1], fc[dtest]), weights=dweight[dtest])
        )
        out[f"day_kl_train_{name}"] = float(
            np.average(kl_rows(day_comp[dtrain + 1], fc[dtrain]), weights=dweight[dtrain])
        )
        # the same forecasts with distances that know where the prototypes lie
        out[f"day_swd_{name}"] = float(
            np.average(
                sliced_wasserstein_rows(day_comp[dtest + 1], fc[dtest], atoms),
                weights=dweight[dtest],
            )
        )
        out[f"day_mmd_{name}"] = float(
            np.average(mmd_rows(day_comp[dtest + 1], fc[dtest], atoms), weights=dweight[dtest])
        )
    if args.dump is not None:
        # what a forecast of the LLM stance needs: every day's composition and its forecasts,
        # and the stance of every prototype's speakers on every day
        slot_stance = corpus.slot_stance()
        scored = np.flatnonzero(~np.isnan(slot_stance))
        slot_day = corpus.slot_window[scored] // per_day
        assignment = reading.slot_assignment.double().cpu().numpy()[scored]
        value = slot_stance[scored]
        classes = stance_bins(value)
        mass = np.zeros((num_days, args.prototypes))
        total = np.zeros((num_days, args.prototypes))
        histogram = np.zeros((num_days, BINS, args.prototypes))
        np.add.at(mass, slot_day, assignment)
        np.add.at(total, slot_day, assignment * value[:, None])
        np.add.at(histogram, (slot_day, classes), assignment)
        window_histogram = np.zeros((days, BINS, args.prototypes), dtype=np.float32)
        np.add.at(window_histogram, (corpus.slot_window[scored], classes), assignment)
        # who speaks: every slot's user by their usual stance, the mean LLM stance of what
        # they endorsed on other days (all days: the target; training days only: what a
        # forecaster may know of a prototype's people)
        event_score = corpus.stance[corpus.event_item]
        known = ~np.isnan(event_score)
        event_user = corpus.slot_user[corpus.event_slot][known]
        event_day = corpus.slot_window[corpus.event_slot][known] // per_day
        event_value = event_score[known]
        all_assignment = reading.slot_assignment.double().cpu().numpy()
        all_day = corpus.slot_window // per_day

        def usual(events: np.ndarray) -> np.ndarray:
            """``(days, BINS, K)`` slots by their user's stance on the other days of ``events``."""
            who, when, value = event_user[events], event_day[events], event_value[events]
            total = np.bincount(who, weights=value, minlength=corpus.num_users)
            count = np.bincount(who, minlength=corpus.num_users)
            pairs, index = np.unique(who * num_days + when, return_inverse=True)
            day_total = np.bincount(index, weights=value)
            day_count = np.bincount(index)
            key = corpus.slot_user * num_days + all_day
            at = np.minimum(np.searchsorted(pairs, key), pairs.size - 1)
            same = pairs[at] == key
            rest = count[corpus.slot_user] - np.where(same, day_count[at], 0)
            rest_total = total[corpus.slot_user] - np.where(same, day_total[at], 0.0)
            has = np.flatnonzero(rest >= 3)
            table = np.zeros((num_days, BINS, args.prototypes))
            bins = stance_bins(rest_total[has] / rest[has])
            np.add.at(table, (all_day[has], bins), all_assignment[has])
            return table

        person = usual(np.ones(event_user.shape[0], dtype=np.bool_))
        person_train = usual(event_day < args.cut)
        person_cover = person.sum((1, 2)) / np.clip(
            np.bincount(all_day, minlength=num_days), 1, None
        )
        surprise = {}
        if args.gain == "kalman":
            # how far every window and day fell from its forecast, in its stated spreads
            window_surprise, day_surprise = forecast_z(model, comp, users, floor, volume_profile)
            surprise = {"window_z": window_surprise, "day_z": day_surprise}
        args.dump.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.dump / f"{args.tag}.npz",
            window_composition=comp,
            window_users=users,
            window_forecast=predicted,
            window_train=train,
            window_test=test,
            window_weight=weight,
            window_classes=window_histogram,
            volume_profile=volume_profile,
            decay=float(model.predictor.decay.detach()),
            composition=day_comp,
            users=day_users,
            train=dtrain,
            test=dtest,
            weight=dweight,
            stance_mass=mass,
            stance_total=total,
            stance_classes=histogram,
            person_classes=person,
            person_train_classes=person_train,
            person_cover=person_cover,
            **surprise,
            **{f"forecast_{name}": fc for name, fc in day_forecasts.items()},
        )
    # --- the same day-ahead forecast, tilted toward the target day's news (and toward wrong days')
    base_clr = np.log(np.clip(day_forecasts["model"], 1e-9, None))
    base_clr -= base_clr.mean(1, keepdims=True)
    for directory in args.news:
        stamp = np.load(directory / "time.npy")
        copies = directory / "copies.npy"
        news = news_composition(
            model,
            corpus,
            torch.from_numpy(np.load(directory / "emb_Qwen3-Embedding-0.6B.npy")),
            np.floor((stamp - start) / 86400).astype(np.int64),
            np.load(copies).astype(np.float64) if copies.exists() else np.ones(stamp.shape[0]),
            num_days,
        )
        news = news - news[: args.cut].mean(0)

        def tilted(shift: int, news: np.ndarray = news) -> tuple[float, float]:
            moved = np.roll(news, shift, axis=0)[1:]
            forecast_clr, gain = news_tilt(base_clr, dclr[1:], moved, dtrain, dweight)
            error = kl_rows(day_comp[dtest + 1], soft(forecast_clr)[dtest])
            return float(np.average(error, weights=dweight[dtest])), gain

        real, gain = tilted(0)
        wrong = [tilted(shift)[0] for shift in range(20, num_days - 20, 9)]
        name = directory.name
        out[f"day_kl_{name}"] = real
        out[f"day_kl_{name}_wrong_days"] = float(np.mean(wrong))
        out[f"{name}_wrong_days_better"] = float(np.mean(np.array(wrong) < real))
        out[f"{name}_gain"] = gain
    if args.gain == "kalman":
        # are the stated uncertainties right? z-scores of the test windows and the test days
        window_z, day_z = forecast_z(model, comp, users, floor, volume_profile)
        for name, z in (("window", window_z[test]), ("day", day_z[dtest])):
            out[f"{name}_z_spread"] = float(z.std())
            out[f"{name}_inside_50"] = float((np.abs(z) < 0.6745).mean())
            out[f"{name}_inside_90"] = float((np.abs(z) < 1.6449).mean())
        out["process_noise"] = float(model.predictor.process.detach())
        out["reading_noise"] = float(model.predictor.noise.detach())
    out["decay"] = float(model.predictor.decay.detach())
    out["pseudo_count"] = float(model.predictor.pseudo_count.detach())
    out["reversion_rho"] = rho
    # sampling noise of a window's composition: two random halves of each test target window
    rng = np.random.default_rng(0)
    assign_np = reading.slot_assignment.double().cpu().numpy()
    split = []
    for day in test + 1:
        rows = np.arange(corpus.window_slots[day], corpus.window_slots[day + 1])
        half = rng.permutation(rows.size) < rows.size // 2
        split.append(
            kl_rows(assign_np[rows[half]].mean(0)[None], assign_np[rows[~half]].mean(0)[None])[0]
        )
    out["kl_noise_target"] = float(np.average(split, weights=weight[test]) / 4)

    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}))
    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "config": asdict(config),
                "args": vars(args) | {"save": str(args.save)},
            },
            args.save / "model.pt",
        )
        (args.save / "scores.json").write_text(json.dumps(out, indent=1))
        np.savez(
            args.save / "reading.npz",
            composition=comp,
            assignment=assign_np.astype(np.float16),
            slot_beliefs=slot_beliefs.astype(np.float16),
            prototypes=model.unit_prototypes().detach().cpu().numpy(),
            train=train,
            test=test,
            day_users=users,
        )


if __name__ == "__main__":
    main()
