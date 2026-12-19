"""CPU routing from a staged schedule and graded probes, independent of experiment archives."""

import numpy as np
import torch

from .domain_reliability import domain_profiles

PLANS = {740: ((37, 10), (10, 30), (2, 35)), 2220: ((37, 20), (10, 140), (4, 20))}
STUDY_PLANS = {13: ((13, 20), (5, 80), (2, 60)), 37: PLANS[2220]}


def trial_orders(blocks, seed, budget, n):
    rng = np.random.default_rng(seed)
    panels = [[rng.permutation(b) for b in blocks] for _ in range(16)]
    ties = np.random.default_rng(seed + budget).random((16, 32, 3, n))
    return panels, ties


def allocate(mass, plan, mode, cap=40, minimum=1):
    counts = np.full(len(mass), minimum, dtype=int)
    result = []
    for stage, total in enumerate(np.cumsum([n for _, n in plan])):
        weights = (
            mass
            if mode == "proportional" or (mode == "first" and not stage)
            else np.ones_like(mass)
        )
        while counts.sum() < total:
            # Largest reduction in sum(w_d^2 / n_d), subject to finite domain banks.
            gain = weights**2 / (counts * (counts + 1))
            counts[np.where(counts < cap, gain, -np.inf).argmax()] += 1
        result.append(counts.copy())
    return np.stack(result)


def race(
    y,
    panel,
    mass,
    plan,
    rule,
    tie_break,
    first=None,
    ties_only=False,
    quotas=None,
    return_finalists=False,
    reserve=None,
):
    """Read new grades only for survivors, retaining each domain's prefix."""
    live = np.broadcast_to(np.arange(len(y)), (len(tie_break), len(y)))
    counts = np.zeros((*live.shape, len(mass)))
    trace = []
    start = np.zeros(len(mass), dtype=int)
    for stage, (size, extra) in enumerate(plan):
        assert live.shape[1] == size
        end = start + extra // len(mass) if quotas is None else quotas[stage]
        assert (
            (end >= start).all()
            and all(k <= len(row) for k, row in zip(end, panel))
            and (end - start).sum() == extra
        )
        for d, (left, right) in enumerate(zip(start, end)):
            if right > left:
                counts[..., d] += y[live[..., None], panel[d][left:right]].sum(-1)
        last = stage == len(plan) - 1
        if last and return_finalists:
            return live
        score = (counts / end) @ mass if last or rule == "weighted" else counts.sum(-1)
        keep = 1 if last else plan[stage + 1][0]
        # Use a fresh random priority per candidate at each stage, shared across policies.
        priority = np.take_along_axis(tie_break[:, stage], live, axis=1)
        keys = (priority, -score.round(12))
        if stage == 0 and first is not None:
            learned = -np.broadcast_to(first, score.shape)
            keys = (priority, learned, keys[-1]) if ties_only else (priority, learned)
        ranked = np.lexsort(keys, axis=1)
        take = ranked[:, :keep]
        if reserve is not None and not last:
            take = reserve(stage, ranked, keep, counts, end)
        live = np.take_along_axis(live, take, axis=1)
        counts = np.take_along_axis(counts, take[..., None], axis=1)
        trace.append(np.bincount(live.ravel(), minlength=len(y)) / len(tie_break))
        start = end
    return np.stack(trace)


def decisions(y, panel, mass, plan, quotas, tie, reserve=None):
    live = race(
        y,
        panel,
        mass,
        plan,
        "weighted",
        tie,
        quotas=quotas,
        return_finalists=True,
        reserve=reserve,
    )
    return live, score_finalists(y, panel, mass, quotas[-1], tie, live)


def score_finalists(y, panel, mass, n, tie, live):
    items = np.concatenate([row[:k] for row, k in zip(panel, n)])
    obs = torch.tensor(y[live[..., None], items], dtype=torch.float64)
    dom = torch.arange(len(n)).repeat_interleave(torch.tensor(n))
    base, delta, rel, _ = domain_profiles(obs, dom, torch.tensor(mass))
    # No estimate of within-domain sampling noise is possible from one probe.
    delta[..., n < 2] = 0
    priority = np.take_along_axis(tie[:, -1], live, 1)

    def pick(scores):
        values = scores.numpy().round(12)
        winners = np.where(
            values == values.max(1, keepdims=True), priority[..., None], np.inf
        ).argmin(1)
        return np.take_along_axis(live, winners, 1)

    return {
        "single": pick(base.expand_as(delta)),
        "direct": pick(base + delta),
        "reliable": pick(base + delta * rel[:, None]),
    }


def outcomes(routes, domains, truth):
    hit = np.empty((len(routes), len(domains)))
    for d in np.unique(domains):
        use = domains == d
        shares = np.stack(
            [np.bincount(row, minlength=len(truth)) for row in routes[:, :, d]]
        )
        hit[:, use] = (shares / routes.shape[1]) @ truth[:, use]
    return hit
