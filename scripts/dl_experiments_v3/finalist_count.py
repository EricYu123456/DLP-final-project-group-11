"""Separate the size of the finalist set from the number of additional grades."""

import numpy as np
import pandas as pd
from external_study import (
    REPORT,
    classifiers,
    llmrouterbench,
    sample_orders,
    setup,
    xroutebench,
)
from finalists import bootstrap
from replay_cpu import (
    STUDY_PLANS,
    allocate,
    decisions,
    load_data,
    outcomes,
    trial_orders,
)
from threadpoolctl import threadpool_limits


def datasets():
    study, grades, dom, mass = load_data()
    q = study["queries"]
    for dataset, ids in study["models"].items():
        panels = []
        for seed, panel in zip(study["seeds"], study["panels"]):
            blocks = [np.flatnonzero(dom[panel] == d) for d in range(len(mass))]
            orders, ties = trial_orders(blocks, seed, 60 * len(ids), len(ids))
            panels.append(
                (
                    grades[np.ix_(ids, panel)],
                    orders,
                    ties,
                    np.array(study["predictions"]),
                )
            )
        yield (
            dataset,
            mass,
            STUDY_PLANS[len(ids)],
            panels,
            dom[q],
            grades[np.ix_(ids, q)],
        )
    for dataset, reader in (
        ("LLMRouterBench", llmrouterbench),
        ("xRouteBench", xroutebench),
    ):
        models, tasks, x, _, dom, y, query, _, labels, truth, orders = reader()
        n = len(models)
        panels = []
        for seed, panel in sample_orders(dom, orders).items():
            pred = classifiers(11, x[panel], dom[panel], query)["neural"]
            blocks = [panel[dom[panel] == d] for d in range(len(tasks))]
            rng = np.random.default_rng(seed)
            orders, ties = [], []
            for _ in range(16):
                orders.append([rng.permutation(b) for b in blocks])
                ties.append(rng.random((32, 3, n)))
            panels.append((y, orders, ties, pred))
        plan = ((n, 20), ((n + 2) // 3, 100), (2, 50))
        yield dataset, np.bincount(dom) / len(dom), plan, panels, labels, truth


def panel_results(panel, mass, plan, labels, truth):
    y, orders, ties, pred = panel
    quota = allocate(mass, plan, "proportional", np.array(list(map(len, orders[0]))))
    trials = [
        decisions(y, order, mass, plan, quota, tie) for order, tie in zip(orders, ties)
    ]
    live = np.concatenate([t[0] for t in trials])
    hits = {}
    for method in ("direct", "single"):
        r = np.concatenate([t[1][method] for t in trials])
        hits[method] = outcomes(r[None], pred, truth)[0]
    rates = np.stack([truth[:, labels == d].mean(1) for d in range(len(mass))], 1)
    best = np.take_along_axis(live, rates[live].argmax(1), axis=1)
    hits["oracle"] = outcomes(best[None], labels, truth)[0]
    return live, hits, quota[-1]


def study(name, mass, plan, panels, labels, truth):
    left = plan[-1][0] * plan[-1][1]
    arms = {
        "two_long": (2, left // 2),
        "four_short": (4, left // 4),
        "two_short": (2, left // 4),
    }
    scores, rows = {}, []
    for arm, final in arms.items():
        schedule = (*plan[:2], final)
        runs = [panel_results(p, mass, schedule, labels, truth) for p in panels]
        selected = np.stack([r[0] for r in runs])
        if arm == "two_long":
            top = selected
        else:
            assert np.array_equal(top, selected[:, :, :2])
        for method in runs[0][1]:
            scores[arm, method] = np.stack([r[1][method] for r in runs])
        scores[arm, "gain"] = scores[arm, "direct"] - scores[arm, "single"]
        rows.append(
            {
                "dataset": name,
                "arm": arm,
                "grades": sum(n * k for n, k in schedule),
                "domain_counts": " ".join(map(str, runs[0][2])),
                **{k: val.mean() for (a, k), val in scores.items() if a == arm},
            }
        )
    pairs = [
        ("four_short", "two_long"),
        ("four_short", "two_short"),
        ("two_long", "two_short"),
    ]
    diffs = {
        (a, b, m): scores[a, m] - scores[b, m]
        for a, b in pairs
        for m in ("direct", "gain")
    }
    _, draws = bootstrap(np.stack(list(diffs.values())), labels, np.arange(len(labels)))
    contrasts = []
    for ((a, b, m), diff), draw in zip(diffs.items(), draws):
        lo, hi = np.quantile(draw, [0.025, 0.975])
        contrasts.append(
            {
                "dataset": name,
                "arm": a,
                "reference": b,
                "metric": m,
                "diff": diff.mean(),
                "low": lo,
                "high": hi,
            }
        )
    return rows, contrasts


if __name__ == "__main__":
    setup("cuda")
    rows, contrasts = [], []
    with threadpool_limits(limits=2):
        for data in datasets():
            r, c = study(*data)
            rows.extend(r)
            contrasts.extend(c)
            print(data[0], c[1], flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "finalist_count.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(contrasts).to_csv(
        REPORT / "finalist_contrasts.csv", index=False, float_format="%.8f"
    )
