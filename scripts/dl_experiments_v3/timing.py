"""Move grade counts between screening rounds at fixed terminal depth and budget."""

import numpy as np
import pandas as pd
from finalist_count import (
    REPORT,
    allocate,
    bootstrap,
    datasets,
    decisions,
    outcomes,
    setup,
)
from threadpoolctl import threadpool_limits


def retime(plan, target):
    (n, _), (middle, _), (k, _) = plan
    budget = sum(m * c for m, c in plan)
    depth = sum(c for _, c in plan)
    options = []
    for first in range(5, depth):
        second, r = divmod(budget - k * depth - (n - k) * first, middle - k)
        if r == 0 and 0 < second < depth - first:
            options.append((abs(first - target), first, second))
    _, a, b = min(options)
    return ((n, a), (middle, b), (k, depth - a - b))


def simulate(mass, plan, panels, labels, truth):
    first, last, scores, trials = [], [], [], []

    def record(stage, ranked, keep, counts, n):
        if stage == 0:
            first.append(ranked[:, :keep])
        return ranked[:, :keep]

    for y, orders, ties, pred in panels:
        quota = allocate(
            mass, plan, "proportional", np.array(list(map(len, orders[0])))
        )
        runs = [
            decisions(y, order, mass, plan, quota, tie, record)
            for order, tie in zip(orders, ties)
        ]
        live = np.concatenate([r[0] for r in runs])
        last.append(live)
        routes = np.stack(
            [np.concatenate([r[1][k] for r in runs]) for k in ("direct", "single")]
        )
        scores.append(outcomes(routes, pred, truth))
        table = np.stack([truth[:, pred == d].sum(1) for d in range(len(mass))], axis=1)
        trials.append(table[routes, np.arange(len(mass))].sum(-1) / len(pred))
    best = truth.sum(1).argmax()
    survived = (np.concatenate(first) == best).any(1)
    final = np.concatenate(last)
    rates = np.stack([truth[:, labels == d].sum(1) for d in range(len(mass))], axis=1)
    upper = rates[final].max(1).sum(1).mean() / len(labels)
    return (
        np.stack(scores, 1),
        np.concatenate(trials, 1),
        survived,
        (final == best).any(1).mean(),
        upper,
    )


def study(name, mass, plan, panels, labels, truth):
    plans = [plan, retime(plan, 30), retime(plan, 40)]
    runs = [simulate(mass, cfg, panels, labels, truth) for cfg in plans]
    hits = np.concatenate([r[0] for r in runs])
    _, draws = bootstrap(hits, labels, np.arange(len(labels)))
    rows, parts = [], []
    for i, (cfg, (_, trials, survived, final, upper)) in enumerate(zip(plans, runs)):
        assert sum(m * c for m, c in cfg) == len(truth) * 60
        row = {
            "dataset": name,
            "target": [20, 30, 40][i],
            "plan": " ".join(f"{m}x{k}" for m, k in cfg),
            "survived": survived.mean(),
            "finalist": final,
            "upper": upper,
        }
        for j, policy in enumerate(("direct", "single")):
            a = 2 * i + j
            lo, hi = np.quantile(draws[a] - draws[j], [0.025, 0.975])
            diff = trials[j] - runs[0][1][j]
            assert np.isclose(diff.mean(), (hits[a] - hits[j]).mean())
            row.update(
                {
                    policy: hits[a].mean(),
                    policy + "_gain": diff.mean(),
                    policy + "_low": lo,
                    policy + "_high": hi,
                }
            )
            if i == 2:
                for before, after in [
                    (True, True),
                    (False, True),
                    (True, False),
                    (False, False),
                ]:
                    use = (runs[0][2] == before) & (survived == after)
                    parts.append(
                        {
                            "dataset": name,
                            "policy": policy,
                            "before": before,
                            "after": after,
                            "share": use.mean(),
                            "contribution": (diff * use).mean(),
                        }
                    )
        rows.append(row)
    return rows, parts


if __name__ == "__main__":
    setup("cuda")
    rows, parts = [], []
    with threadpool_limits(limits=2):
        for data in datasets():
            a, b = study(*data)
            rows.extend(a)
            parts.extend(b)
            print(data[0], a[-1]["direct_gain"], flush=True)
    pd.DataFrame(rows).to_csv(REPORT / "timing.csv", index=False, float_format="%.8f")
    pd.DataFrame(parts).to_csv(
        REPORT / "timing_parts.csv", index=False, float_format="%.8f"
    )
