"""Development runner of BeliefWMv6 on one corpus: train once, print every score."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from beliefwm.v6.data import Corpus, load_corpus
from beliefwm.v6.evaluate import (
    eta_squared,
    forecast,
    forecast_days,
    kl_rows,
    mutual_information,
    news_composition,
    news_tilt,
    read,
    ridge_r2,
    user_table,
)
from beliefwm.v6.fit import FitConfig, fit
from beliefwm.v6.model import V6Config

T0 = 1654041600.0  # 2022-06-01 UTC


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
        beliefs = torch.nn.functional.normalize(slots @ basis, dim=1)
        centers = beliefs[
            torch.randperm(beliefs.shape[0], generator=generator)[: config.prototypes].to(
                beliefs.device
            )
        ]
        for _ in range(50):
            label = (beliefs @ centers.T).argmax(1)
            centers = torch.nn.functional.normalize(
                torch.zeros_like(centers).index_add_(0, label, beliefs), dim=1
            )
        model.prototypes.copy_(centers)
        model.slow_encoder.load_state_dict(model.encoder.state_dict())
    return model


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cut", type=int, default=115, help="first test day")
    parser.add_argument("--until", type=int, default=None, help="first day after the test block")
    parser.add_argument(
        "--fold", type=int, default=None, help="expanding fold 0..4: sets --cut and --until"
    )
    parser.add_argument("--hours", type=int, default=3)
    parser.add_argument("--no-balance", action="store_true")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--horizons", type=int, default=1)
    parser.add_argument("--gain", choices=["count", "constant", "none"], default="count")
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--run-length", type=int, default=24)
    parser.add_argument("--burn-in", type=int, default=8)
    parser.add_argument("--encoder-dynamics", action="store_true")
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
        "--baseline", choices=["", "pca"], default="", help="PCA beliefs + k-means prototypes"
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
    args = parser.parse_args()

    if args.fold is not None:
        edges = np.linspace(83, 166, 6).round().astype(int)
        args.cut, args.until = int(edges[args.fold]), int(edges[args.fold + 1])
    corpus = load_corpus(
        Path("outputs/reactions/uk_liz_truss"),
        start=T0,
        center_before_day=args.cut,
        hours=args.hours,
        device=args.device,
    )
    days = corpus.num_windows
    per_day = corpus.per_day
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
        momentum=args.momentum,
        gain=args.gain,
    )
    settings = FitConfig(
        steps=args.steps,
        person_weight=args.person_weight,
        dynamics_weight=args.dynamics_weight,
        encoder_dynamics=args.encoder_dynamics,
        min_users=floor,
        horizons=args.horizons,
        runs=args.runs,
        run_length=args.run_length,
        burn_in=args.burn_in,
        seed=args.seed,
        set_size=args.set_size,
        min_items=args.min_items,
    )
    if args.baseline == "pca":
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
        init = pca_model(corpus, config, cut, args.seed)
        model = fit(corpus, cut, config, settings, init=init)
    else:
        model = fit(corpus, cut, config, settings)
    reading = read(model, corpus)
    out: dict[str, float | str] = {"tag": args.tag}

    # --- representation: user stance from mean belief, before and after the cut
    slot_beliefs = torch.nn.functional.normalize(reading.slot_beliefs, dim=1).double().cpu().numpy()
    for name, period in (("pre", (0, cut)), ("post", (cut, end))):
        _, features, stance = user_table(corpus, slot_beliefs, period)
        out[f"user_r2_{name}"] = ridge_r2(features, stance)
        _, soft, _ = user_table(corpus, reading.slot_assignment.double().cpu().numpy(), period)
        out[f"user_r2_proto_{name}"] = ridge_r2(soft, stance)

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

    # --- prototypes: stance or topic? item level, hard assignment
    item_proto = model.scores(reading.item_beliefs).argmax(1).cpu().numpy()
    used = np.unique(corpus.event_item)
    topic = topics(corpus, 30, Path("outputs/v6/topics30.npy"))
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
    for name, fc in day_forecasts.items():
        out[f"day_kl_{name}"] = float(
            np.average(kl_rows(day_comp[dtest + 1], fc[dtest]), weights=dweight[dtest])
        )
        out[f"day_kl_train_{name}"] = float(
            np.average(kl_rows(day_comp[dtrain + 1], fc[dtrain]), weights=dweight[dtrain])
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
            np.floor((stamp - T0) / 86400).astype(np.int64),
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
