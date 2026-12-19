"""Resolve domain ties and overrides from graded probes and frozen text projections."""

import numpy as np

from .staged import allocate, decisions


def double_center(y):
    centered = y - y.mean(-1, keepdims=True)
    return centered - centered.mean(-2, keepdims=True)


def weights(support, query, penalty=10):
    mean = support.mean(0)
    z, q = support - mean, query - mean
    scale = np.square(z).sum() / len(z)
    return np.linalg.solve(
        z @ z.T + np.eye(len(z)) * max(1e-12, penalty * scale), z @ q.T
    )


def finalists(panel, mass, plan):
    y, orders, ties, _ = panel
    quota = allocate(mass, plan, "proportional", np.array(list(map(len, orders[0]))))
    all_live, profiles, winners = [], [], []
    for order, tie in zip(orders, ties):
        live, r = decisions(y, order, mass, plan, quota, tie)
        priority = np.take_along_axis(tie[:, -1], live, 1)
        live = np.take_along_axis(live, priority.argsort(1), 1)
        means = np.stack(
            [
                y[live[..., None], row[:k]].mean(2, dtype=float)
                for row, k in zip(order, quota[-1])
            ],
            2,
        )
        assert np.array_equal(np.take_along_axis(live, means.argmax(1), 1), r["direct"])
        all_live.append(live)
        profiles.append(means)
        winners.append(r["single"][:, 0])
    return np.concatenate(all_live), np.concatenate(profiles), np.concatenate(winners)


def shuffle(chosen, cells, truth):
    out = np.empty(len(cells))
    for c in np.unique(cells):
        use = cells == c
        counts = np.bincount(chosen[:, use].ravel(), minlength=len(truth))
        out[use] = (counts / counts.sum()) @ truth[:, use]
    return out


def override(means, top, p):
    score = (means @ p.T).round(12)
    replace = score.max(1) > np.where(top, score, -np.inf).max(1)
    return replace, score.argmax(1)


def panel_routes(y, orders, ties, mass, plan, p, features, lookup):
    live, means, single = finalists((y, orders, ties, None), mass, plan)
    n = allocate(mass, plan, "proportional")[-1]
    pred = p.argmax(1)
    first = means[:, :, pred]
    top = first == first.max(1, keepdims=True)
    hard = first.argmax(1)
    neural = hard.copy()
    for i, order in enumerate(orders):
        rows = np.arange(len(ties[i])) + i * len(ties[i])
        for d, k in enumerate(n):
            contenders = means[rows, :, d]
            tied = contenders == contenders.max(1, keepdims=True)
            use = tied.sum(1) > 1
            q = np.flatnonzero(pred == d)
            if not use.any() or not len(q):
                continue
            subset = rows[use]
            items = order[d][:k]
            obs = y[live[subset, ..., None], items].astype(float)
            w = weights(features[lookup[items]], features[len(features) - len(p) + q])
            score = double_center(obs) @ w
            neural[np.ix_(subset, q)] = np.where(
                tied[use, :, None], score, -np.inf
            ).argmax(1)
    take, best = override(means, top, p)
    adjusted = p * np.sqrt(mass)
    alt, other = override(means, top, adjusted / adjusted.sum(1, keepdims=True))
    choices = [
        hard,
        neural,
        np.where(take, best, hard),
        np.where(take, best, neural),
        np.where(alt, other, neural),
    ]
    return [np.take_along_axis(live, c, 1) for c in choices], single, top.sum(1) > 1
