"""Choose between single and specialized routing with already graded finalist items."""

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


def gate(y, order, n, live, tie, mass, routes):
    rng = np.random.default_rng(3101)
    items = [row[:k] for row, k in zip(order, n)]
    priority = np.take_along_axis(tie[:, -1], live, 1)

    def pick(value):
        value = value.round(12)
        return np.where(
            value == value.max(1, keepdims=True), priority[..., None], np.inf
        ).argmin(1)

    gains = []
    assert min(n) >= 4
    for i in range(8):
        if i:
            items = [rng.permutation(row) for row in items]
        halves = [
            np.stack([y[live[..., None], row[j::2]].mean(2) for row in items], 2)
            for j in (0, 1)
        ]
        agreement = np.ones_like(routes["direct"], bool)
        for train, test in (halves, halves[::-1]):
            single = pick((train @ mass)[..., None])
            direct = pick(train)
            diff = np.take_along_axis(test, direct[:, None], 1) - np.take_along_axis(
                test, single[:, None], 1
            )
            gains.append(diff[:, 0] @ mass)
            if not i:
                agreement &= np.take_along_axis(live, direct, 1) == routes["direct"]
                agreement &= (
                    train.max(1)
                    > np.take_along_axis(
                        train,
                        np.where(live == routes["single"][:, :1])[1][:, None, None],
                        1,
                    )[:, 0]
                )
        if not i:
            routes["agree"] = np.where(agreement, routes["direct"], routes["single"])
    gain = np.mean(gains, 0)
    routes["cv"] = np.where(gain[:, None] > 1e-12, routes["direct"], routes["single"])
    return gain


def study(name, mass, plan, panels, labels, truth):
    methods = ("single", "direct", "cv", "agree")
    scores, changes, gains, results = [], [], [], []
    for y, orders, ties, pred in panels:
        quota = allocate(
            mass, plan, "proportional", np.array(list(map(len, orders[0])))
        )
        runs = []
        for order, tie in zip(orders, ties):
            live, r = decisions(y, order, mass, plan, quota, tie)
            gains.append(gate(y, order, quota[-1], live, tie, mass, r))
            runs.append(np.stack([r[k] for k in methods]))
        routes = np.concatenate(runs, 1)
        scores.append(outcomes(routes, pred, truth))
        changes.append((routes != routes[0]).sum(1))
        table = np.stack([truth[:, pred == d].sum(1) for d in range(len(mass))], 1)
        results.append(table[routes, np.arange(len(mass))].sum(-1) / len(pred))
    hits = np.stack(scores, 1)
    gain = np.concatenate(gains)
    change = np.sum(changes, 0)
    rate = np.divide(change[3], change[1], out=np.zeros(len(mass)), where=change[1] > 0)
    freq = (gain > 1e-12).mean()
    expected = np.stack(
        [
            hits[0] + (hits[1] - hits[0]) * f
            for f in (freq, np.stack([rate[p[-1]] for p in panels]))
        ]
    )
    _, draws = bootstrap(
        np.concatenate([hits, expected]), labels, np.arange(len(labels))
    )
    trials = np.concatenate(results, 1)
    rows = []
    for i, method in enumerate(methods):
        row = dict(
            dataset=name,
            method=method,
            accuracy=hits[i].mean(),
            switch_share=change[i].sum() / len(gain) / len(mass),
            worse_than_single=(trials[i] < trials[0]).mean(),
            better_than_single=(trials[i] > trials[0]).mean(),
        )
        refs = {"single": 0, "direct": 1}
        if i >= 2:
            refs["random"] = i + 2
        if i == 2:
            row.update(use_direct=freq, est_gain=gain.mean())
        for key, j in refs.items():
            low, high = np.quantile(draws[i] - draws[j], [0.025, 0.975])
            row.update(
                {
                    key + "_gain": hits[i].mean()
                    - (hits[j] if j < 4 else expected[j - 4]).mean(),
                    key + "_low": low,
                    key + "_high": high,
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
            print(data[0], [r["accuracy"] for r in rows[-4:]], flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "probe_gate.csv", index=False, float_format="%.8f"
    )
