"""Can a network pick the best challenger, including runners-up in probe accuracy?"""

import numpy as np
import pandas as pd
from challenge import (
    allocate,
    candidate_features,
    decisions,
    outcomes,
    simulations,
    train,
)
from finalist_count import REPORT, bootstrap, datasets, setup
from threadpoolctl import threadpool_limits


def routes_for_panel(panel, mass, plan, old, new):
    y, orders, ties, _ = panel
    quota = allocate(mass, plan, "proportional", np.array(list(map(len, orders[0]))))
    entries = [
        decisions(y, order, mass, plan, quota, tie) for order, tie in zip(orders, ties)
    ]
    x = np.concatenate(
        [
            candidate_features(y, order, quota[-1], mass, live, r["single"])
            for order, (live, r) in zip(orders, entries)
        ]
    )
    live = np.concatenate([e[0] for e in entries])
    routes = {
        k: np.concatenate([r[k] for _, r in entries]) for k in ("single", "direct")
    }
    winner, domain = routes.values()
    nominated = live[..., None] == domain[:, None, :]
    priority = np.take_along_axis(np.concatenate(ties)[:, -1], live, axis=1)

    def choose(scores):
        scores = scores.round(10)
        tied = scores == scores.max(1, keepdims=True)
        idx = np.where(tied, priority[..., None], np.inf).argmin(1)
        return np.take_along_axis(live, idx, axis=1)

    # A domain tie goes to the highest overall score, then the shared random priority.
    accuracy = x[..., 3]
    overall = accuracy @ mass
    routes["overall_tie"] = choose(
        np.where(
            accuracy == accuracy.max(1, keepdims=True), overall[..., None], -np.inf
        )
    )
    z = (x * nominated[..., None]).sum(1)
    routes["old_gate"] = np.where(old(z)[0] > 0, domain, winner)
    neural, linear = new(x)
    routes["restricted"] = np.where((neural * nominated).sum(1) > 0, domain, winner)
    for method, scores in (("linear", linear), ("neural", neural)):
        scores = np.where(live[..., None] == winner[:, None, :], 0, scores)
        routes[method] = np.where(scores.max(1) > 0, choose(scores), winner)
    return routes


def study(old, new, name, mass, plan, panels, labels, truth):
    runs, extra = [], []
    for panel in panels:
        routes = routes_for_panel(panel, mass, plan, old, new)
        pred = panel[-1]
        traffic = np.bincount(pred, minlength=len(mass)) / len(pred)
        runs.append(outcomes(np.stack(list(routes.values())), pred, truth))
        extra.append(
            [
                ((r != routes["single"]) & (r != routes["direct"])).mean(0) @ traffic
                for r in routes.values()
            ]
        )
    hits = np.stack(runs, 1)
    _, draws = bootstrap(hits, labels, np.arange(len(labels)))
    i = list(routes).index("neural")
    rows = []
    for j, method in enumerate(routes):
        lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
        rows.append(
            {
                "dataset": name,
                "method": method,
                "accuracy": hits[j].mean(),
                "other_share": np.mean(extra, axis=0)[j],
                "neural_minus_method": (hits[i] - hits[j]).mean(),
                "low": lo,
                "high": hi,
            }
        )
    return rows


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        old, new = map(train, simulations(all_finalists=True))
        rows = []
        for data in datasets():
            rows.extend(study(old, new, *data))
            print(data[0], rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPORT / "rerank.csv", index=False, float_format="%.8f")
