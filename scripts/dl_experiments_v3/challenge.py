"""Learn when to accept a domain winner over the overall champion."""

import numpy as np
import pandas as pd
import torch
from replay_cpu import STUDY_PLANS, allocate, decisions, load_data, outcomes
from threadpoolctl import threadpool_limits
from torch import nn


def contrasts(y, order, n, mass, routes, finalists):
    champion, challenger = routes["single"], routes["direct"]
    stats = []
    for d, k in enumerate(n):
        items = order[d][:k]
        a = y[champion[:, d, None], items].astype(float)
        b = y[challenger[:, d, None], items].astype(float)
        stats.append(
            np.stack([(b > a).sum(1), (a > b).sum(1), a.mean(1), b.mean(1)], -1)
        )
    wins, losses, baseline, expert = np.moveaxis(np.stack(stats, 1), -1, 0)
    # For each challenger, compare its overall score against the champion.
    gap = np.zeros_like(baseline)
    for d, k in enumerate(n):
        gap += mass[d] * (
            y[challenger[..., None], order[d][:k]].mean(-1) - baseline[:, d, None]
        )
    shape = baseline.shape
    x = np.stack(
        [
            wins / n,
            losses / n,
            baseline,
            expert,
            gap,
            np.broadcast_to(np.log(n), shape),
            np.broadcast_to(mass, shape),
            np.full(shape, finalists),
        ],
        -1,
    )
    return x, (wins - losses) / np.sqrt(np.maximum(wins + losses, 1))


def candidate_features(y, order, n, mass, live, winner):
    """Compare every finalist with the overall winner, on the same paid probes."""
    batch, k = live.shape
    routes = {
        "single": np.repeat(winner, k, axis=0),
        "direct": np.broadcast_to(live.reshape(-1, 1), (batch * k, len(mass))),
    }
    x, _ = contrasts(y, order, n, mass, routes, k)
    return x.reshape(batch, k, len(mass), -1)


def simulations(all_finalists=False):
    study, grades, dom, _ = load_data()
    ids = study["training_models"]
    assert set(ids).isdisjoint(study["models"]["expanded_37"])
    bank = np.array(study["bank"])
    y = grades[np.ix_(ids, bank)]
    rng = np.random.default_rng(1711)
    features, targets = [], []
    comparisons, margins = [], []
    for plan in [
        *STUDY_PLANS.values(),
        ((20, 20), (7, 100), (2, 50)),
        ((15, 20), (5, 100), (2, 50)),
    ]:
        domains = [1, 2, 3] if plan[0][0] == 20 else range(5)
        blocks = [np.flatnonzero(dom[bank] == d) for d in domains]
        sizes = np.array(list(map(len, blocks)))
        mass = sizes / sizes.sum()
        # The two smallest training domains have just 21 and 38 items.
        quota = allocate(mass, plan, "proportional", np.minimum(64, sizes // 2))
        n = quota[-1]
        totals = np.stack([y[:, b].sum(1) for b in blocks], 1)
        for _ in range(512):
            models = rng.choice(len(y), plan[0][0], replace=False)
            order = [rng.choice(b, k, replace=False) for b, k in zip(blocks, n)]
            tie = rng.random((1, 3, len(models)))
            pool = y[models]
            live, routes = decisions(pool, order, mass, plan, quota, tie)
            x, _ = contrasts(pool, order, n, mass, routes, live.shape[1])
            used = np.stack([pool[:, b].sum(1) for b in order], 1)
            remaining = (totals[models] - used) / (sizes - n)
            a, b = routes["single"][0], routes["direct"][0]
            d = np.flatnonzero(a != b)
            features.append(x[0, d])
            targets.append(remaining[b[d], d] - remaining[a[d], d])
            if all_finalists:
                z = candidate_features(pool, order, n, mass, live, routes["single"])[0]
                other = live[0] != a[0]
                # Each simulation-domain pair has weight three, divided equally
                # among its one or three challengers. Keep the same draws for both fits.
                repeats = 3 // other.sum()
                delta = remaining[live[0, other]] - remaining[a[0]]
                comparisons.append(
                    np.repeat(z[other].reshape(-1, z.shape[-1]), repeats, axis=0)
                )
                margins.append(np.repeat(delta.ravel(), repeats))
    nominated = np.concatenate(features), np.concatenate(targets)
    if all_finalists:
        return nominated, (np.concatenate(comparisons), np.concatenate(margins))
    return nominated


def train(samples=None, features=slice(None)):
    x, y = simulations() if samples is None else samples
    x = x[:, features]
    center, scale = x.mean(0), x.std(0).clip(1e-6)
    train_x = torch.tensor((x - center) / scale, dtype=torch.float32)
    target = torch.tensor(y[:, None], dtype=torch.float32)
    models = []
    width = x.shape[1]
    for seed in (11, 23, 37):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(width, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(400):
            idx = torch.randint(len(x), (128,))
            loss = nn.functional.mse_loss(net(train_x[idx]), target[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        models.append(net.eval())
    coef = np.linalg.lstsq(np.c_[np.ones(len(x)), (x - center) / scale], y, rcond=None)[
        0
    ]

    @torch.no_grad()
    def predict(z):
        z = (z[..., features] - center) / scale
        batch = torch.as_tensor(z, dtype=torch.float32)
        scores = np.stack([net(batch).numpy()[..., 0] for net in models])
        return scores.mean(0), z @ coef[1:] + coef[0]

    return predict


def rank_at_count(scores, eligible, count):
    """Equal probability for all ties at the cutoff, including repeated trials."""
    weights = np.zeros_like(scores, dtype=float)
    for d, k in enumerate(count):
        if k:
            s = scores[eligible[:, d], d].round(8)
            cutoff = np.partition(s, -k)[-k]
            fraction = (k - (s > cutoff).sum()) / (s == cutoff).sum()
            weights[eligible[:, d], d] = (s > cutoff) + fraction * (s == cutoff)
    return weights


def matched_hits(routes, linear, paired, pred, truth):
    winner, expert = routes["single"], routes["direct"]
    eligible = expert != winner
    switched = routes["neural"] != winner
    count = switched.sum(0)
    traffic = np.bincount(pred, minlength=len(count))
    eligible_n = eligible.sum(0)
    weights = {
        "random": eligible * ((count @ traffic) / max(1, eligible_n @ traffic)),
        "domain_random": eligible * (count / eligible_n.clip(min=1)),
        "rank_linear": rank_at_count(linear, eligible, count),
        "rank_paired": rank_at_count(paired, eligible, count),
    }
    results = {}
    for name, w in weights.items():
        assert np.isclose(w.sum(0) @ traffic, count @ traffic)
        if name != "random":
            assert np.allclose(w.sum(0), count)
        hit = np.empty(len(pred))
        for d in np.unique(pred):
            share = np.bincount(winner[:, d], weights=1 - w[:, d], minlength=len(truth))
            share += np.bincount(expert[:, d], weights=w[:, d], minlength=len(truth))
            hit[pred == d] = (share / len(w)) @ truth[:, pred == d]
        results[name] = hit
    return results


def panel_features(y, orders, ties, mass, plan):
    quota = allocate(mass, plan, "proportional", np.array(list(map(len, orders[0]))))
    results = [
        decisions(y, order, mass, plan, quota, tie) for order, tie in zip(orders, ties)
    ]
    live = np.concatenate([r[0] for r in results])
    trials = [r[1] for r in results]
    routes = {k: np.concatenate([t[k] for t in trials]) for k in trials[0]}
    stats = [
        contrasts(y, o, quota[-1], mass, t, plan[-1][0]) for o, t in zip(orders, trials)
    ]
    x, paired = (np.concatenate(v) for v in zip(*stats))
    return live, routes, x, paired


def evaluate(predict, dataset, mass, plan, panels, labels, truth):
    from finalists import bootstrap

    runs, switches = [], []
    for y, orders, ties, pred in panels:
        _, routes, x, paired = panel_features(y, orders, ties, mass, plan)
        neural, linear = predict(x)
        for name, accept in (
            ("paired", paired > 1),
            ("linear", linear > 0),
            ("neural", neural > 0),
        ):
            routes[name] = np.where(accept, routes["direct"], routes["single"])
        runs.append({k: outcomes(v[None], pred, truth)[0] for k, v in routes.items()})
        runs[-1].update(matched_hits(routes, linear, paired, pred, truth))
        traffic = np.bincount(pred, minlength=len(mass)) / len(pred)
        switches.append(
            {k: (v != routes["single"]).mean(0) @ traffic for k, v in routes.items()}
        )
    methods = list(runs[0])
    hits = np.stack([[r[k] for r in runs] for k in methods])
    _, draws = bootstrap(hits, labels, np.arange(len(labels)))
    rows = []
    for i, name in enumerate(methods):
        row = {
            "dataset": dataset,
            "method": name,
            "accuracy": hits[i].mean(),
            "switch_rate": np.mean([s.get(name, s["neural"]) for s in switches]),
        }
        for ref in ("single", "direct", "linear", "paired", "neural"):
            j = methods.index(ref)
            lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
            row.update(
                {
                    f"vs_{ref}": (hits[i] - hits[j]).mean(),
                    f"low_{ref}": lo,
                    f"high_{ref}": hi,
                }
            )
        rows.append(row)
    return rows


if __name__ == "__main__":
    from finalist_count import REPORT, datasets, setup

    setup("cuda")
    rows = []
    with threadpool_limits(limits=2):
        predict = train()
        for data in datasets():
            rows.extend(evaluate(predict, *data))
            print(data[0], "complete", flush=True)
    df = pd.DataFrame(rows)
    matched = df.method.isin(["random", "domain_random", "rank_linear", "rank_paired"])
    df[~matched].to_csv(REPORT / "challenge.csv", index=False, float_format="%.8f")
    df[matched | (df.method == "neural")].to_csv(
        REPORT / "matched.csv", index=False, float_format="%.8f"
    )
