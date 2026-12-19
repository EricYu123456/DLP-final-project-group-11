"""Matched 13-candidate subpools, with shared priorities by model ID."""

import numpy as np
import pandas as pd
from finalists import REPORT, Protocol
from replay_cpu import STUDY_PLANS, allocate, load_data, trial_orders
from timing import retime


def rosters(best):
    rng = np.random.default_rng(3007)
    groups = {"audited": [np.arange(13)]}
    for name, pool in (("additional", np.arange(13, 37)), ("all", np.arange(37))):
        groups[name] = [rng.choice(pool, 13, False) for _ in range(100)]
    other = np.delete(np.arange(37), best)
    base = [rng.choice(other, 13, False) for _ in range(100)]
    groups["control"] = base
    groups["add_best"] = [np.r_[r[:12], best] for r in base]
    return [name for name, rows in groups.items() for _ in rows], np.vstack(
        list(groups.values())
    )


def play(pool, panel_y, order, priorities, quotas, mass, rates):
    # Common counterfactual scores are looked up only for models still in the race.
    live = np.broadcast_to(pool[:, None, :], (len(pool), len(priorities), 13))
    sample = np.arange(len(priorities))[None, :, None]
    for stage, k in enumerate(quotas):
        means = np.stack(
            [panel_y[:, b[:n]].mean(1, dtype=float) for n, b in zip(k, order)], 1
        )
        total = (means @ mass).round(12)
        tie = priorities[:, stage][sample, live]
        if stage < 2:
            keep = np.lexsort((tie, -total[live]), axis=2)[
                :, :, : 5 if stage == 0 else 2
            ]
            live = np.take_along_axis(live, keep, axis=2)
    a, b = live[:, :, 0], live[:, :, 1]

    def choose(x, y):
        return (x > y) | ((x == y) & (tie[:, :, 0] < tie[:, :, 1]))

    single = np.where(choose(total[a], total[b]), a, b)
    hit = np.zeros_like(single, dtype=float)
    for d in range(len(mass)):
        expert = np.where(choose(means[a, d], means[b, d]), a, b)
        hit += rates[expert, d]
    return np.stack([rates.sum(1)[single].mean(1), hit.mean(1)], 1)


def run():
    study, grades, dom, mass = load_data()
    ids = np.array(study["models"]["expanded_37"])
    assert np.array_equal(ids[:13], study["models"]["audited_13"])
    p = Protocol()
    active = p.ids[p.study["active"]]
    q = np.array(study["queries"])
    assert not np.intersect1d(active, q).size
    y = grades[ids]
    best = y[:, active].mean(1).argmax()
    group, pool = rosters(best)
    pred = np.array(study["predictions"])
    rates = np.stack(
        [y[:, q[pred == d]].sum(1, dtype=float) / len(q) for d in range(5)], 1
    )
    plan = STUDY_PLANS[13]
    budgets = [allocate(mass, cfg, "proportional") for cfg in (plan, retime(plan, 30))]
    totals = np.zeros((len(pool), 2, 2))
    for seed, panel in zip(study["seeds"], study["panels"]):
        blocks = [np.flatnonzero(dom[panel] == d) for d in range(5)]
        orders, ties = trial_orders(blocks, seed, 780, 13)
        additional = np.random.default_rng(seed + 30000).random((*ties.shape[:-1], 24))
        for order, tie in zip(orders, np.concatenate([ties, additional], axis=-1)):
            for i, quota in enumerate(budgets):
                totals[:, i] += play(pool, y[:, panel], order, tie, quota, mass, rates)
    totals /= len(study["panels"]) * len(orders)
    print("Active winner", ids[best])
    rows = pd.DataFrame(
        {
            "group": group,
            "roster": [" ".join(map(str, ids[r])) for r in pool],
            "has_winner": (pool == best).any(1),
            "single": totals[:, 0, 0],
            "direct": totals[:, 0, 1],
            "later": totals[:, 1, 1],
            "specialization": totals[:, 0, 1] - totals[:, 0, 0],
            "delay": totals[:, 1, 1] - totals[:, 0, 1],
        }
    )
    print(rows.groupby("group")[["single", "direct", "specialization", "delay"]].mean())
    return rows


if __name__ == "__main__":
    run().to_csv(REPORT / "subpools.csv", index=False, float_format="%.8f")
