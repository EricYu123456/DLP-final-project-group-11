"""Decide whether to extend screening using only the first 20 shared probes."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from timing import (
    REPORT,
    allocate,
    bootstrap,
    datasets,
    decisions,
    outcomes,
    retime,
    setup,
)


def signals(y, order, mass, n, keep, tie, rng):
    rows = [y[:, o[:k]] for o, k in zip(order, n)]
    assert n.sum() == 20
    scores = np.stack([r.mean(1) for r in rows], 1) @ mass
    ranked = np.lexsort(
        (tie[:, 0], -np.broadcast_to(scores.round(12), tie[:, 0].shape))
    )
    d = mass.argmax()
    small = np.diff(np.sort(-scores))[keep - 1] <= mass[d] / n[d] + 1e-12
    # Same within-domain resample for every model. Keep the original tie priorities.
    sampled = sum(
        w * (rng.multinomial(k, np.full(k, 1 / k), size=256) @ r.T) / k
        for w, r, k in zip(mass, rows, n)
    ).round(12)
    leaders = sampled == sampled.max(1, keepdims=True)
    winner = np.where(leaders, tie[:, 0, None, :], np.inf).argmin(2)
    risk = (winner[:, :, None] == ranked[:, None, keep:]).any(2).mean(1)
    return np.stack([np.full(len(tie), small), risk >= 0.10]), (
        leaders.sum(1) > 1
    ).mean()


def study(name, mass, plan, panels, labels, truth):
    plans = [plan, retime(plan, 30), retime(plan, 40)]
    rates = truth.mean(1)
    best = rates.argmax()
    rng = np.random.default_rng(3201)
    tieshares, stats, scores = [], [], []
    for y, orders, ties, pred in panels:
        caps = np.array(list(map(len, orders[0])))
        qs = [allocate(mass, p, "proportional", caps) for p in plans]
        assert all((q[0] >= qs[0][0]).all() for q in qs)
        runs = []
        for order, tie in zip(orders, ties):
            switch, tied = signals(y, order, mass, qs[0][0], plan[1][0], tie, rng)
            tieshares.append(tied)
            first = []

            def record(stage, ranked, keep, counts, n):
                if stage == 0:
                    first.append(ranked[:, :keep])
                return ranked[:, :keep]

            results = [
                decisions(y, order, mass, p, q, tie, record) for p, q in zip(plans, qs)
            ]
            route = np.stack([r["direct"] for _, r in results])
            passed = (np.stack(first) == best).any(2)
            loss = rates.max() - rates[np.stack(first)].max(2)
            finalist = (np.stack([r[0] for r in results]) == best).any(2)
            stats.append((switch, passed, loss, finalist))
            runs.append(
                np.stack(
                    [
                        *route,
                        *[
                            np.where(use[:, None], late, route[0])
                            for late in route[1:]
                            for use in switch
                        ],
                    ]
                )
            )
        scores.append(outcomes(np.concatenate(runs, 1), pred, truth))
    hits = np.stack(scores, 1)
    sw, passed, loss, finalist = [np.concatenate(a, 1) for a in zip(*stats)]
    _, draws = bootstrap(hits, labels, np.arange(len(labels)))
    rows = []
    for t in (1, 2):
        for j, key in enumerate(["gap", "bootstrap"]):
            a = 3 + (t - 1) * 2 + j
            f = sw[j].mean()
            rescued = ~passed[0] & sw[j] & passed[t]
            row = dict(
                dataset=name,
                late=plans[t][0][1],
                signal=key,
                trigger=f,
                bootstrap_tie=np.mean(tieshares),
                lost=(~passed[0]).sum(),
                rescued=rescued.sum(),
                rescued_final=(rescued & finalist[t]).sum(),
                new_loss=(passed[0] & sw[j] & ~passed[t]).sum(),
                regret_20=loss[0].mean(),
                regret=np.where(sw[j], loss[t], loss[0]).mean(),
                regret_late=loss[t].mean(),
                early=hits[0].mean(),
                late_accuracy=hits[t].mean(),
                accuracy=hits[a].mean(),
            )
            for ref, w in [("early", 0), ("late", 1), ("random", f)]:
                delta = draws[a] - ((1 - w) * draws[0] + w * draws[t])
                lo, hi = np.quantile(delta, [0.025, 0.975])
                row.update(
                    {
                        ref + "_gain": (
                            hits[a] - (1 - w) * hits[0] - w * hits[t]
                        ).mean(),
                        ref + "_low": lo,
                        ref + "_high": hi,
                    }
                )
            rows.append(row)
    return rows


if __name__ == "__main__":
    setup("cuda")
    rows = []
    with threadpool_limits(limits=2):
        for data in datasets():
            rows.extend(study(*data))
            print(data[0], [round(r["trigger"], 3) for r in rows[-4:]], flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "early_signal.csv", index=False, float_format="%.8f"
    )
