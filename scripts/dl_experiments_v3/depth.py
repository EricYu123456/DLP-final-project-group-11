"""Cross the selection of four finalists with the grades used for final scoring."""

from collections import defaultdict

import numpy as np
import pandas as pd
from finalist_count import REPORT, allocate, bootstrap, datasets, outcomes, setup
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.staged import race, score_finalists


def study():
    _, mass, plan, panels, labels, truth = next(
        data for data in datasets() if data[0] == "expanded_37"
    )
    flat = ((37, 60), (4, 0))
    late = ((37, 40), (10, 30), (4, 110))
    deep = allocate(mass, plan, "proportional")[-1]
    shallow = allocate(mass, flat, "proportional")[-1]
    # A truncated decision cannot refund the probes already used to select the roster.
    configs = {
        "staged_180": (plan, 1, deep, 2220),
        "staged_60": (plan, 1, shallow, 2140),
        "flat_60": (flat, 1, shallow, 2220),
        "flat_180": (flat, 1, deep, 2700),
        "late_180": (late, 1, deep, 2220),
    }
    for f in (2, 4, 8, 12):
        n = allocate(mass, flat, "proportional", minimum=f)[-1]
        configs[f"floor_{f}"] = (flat, f, n, 2220)
    quotas = {
        (p, f): allocate(mass, p, "proportional", minimum=f)
        for p, f, _, _ in configs.values()
    }
    results, overlap = defaultdict(list), defaultdict(list)
    for y, orders, ties, pred in panels:
        trials = defaultdict(list)
        for order, tie in zip(orders, ties):
            rosters = {}
            for (p, f), q in quotas.items():
                t = np.repeat(tie[:, -1:], 2, axis=1) if p == flat else tie
                rosters[p, f] = race(
                    y, order, mass, p, "weighted", t, quotas=q, return_finalists=True
                )
            for name, (p, f, n, _) in configs.items():
                live = rosters[p, f]
                shared = (live[:, :, None] == rosters[plan, 1][:, None, :]).any(2)
                overlap[name].append(shared.mean())
                r = score_finalists(y, order, mass, n, tie, live)
                for m in ("single", "direct"):
                    trials[name, m].append(r[m])
        for key, choices in trials.items():
            results[key].append(outcomes(np.concatenate(choices)[None], pred, truth)[0])
    keys = list(results)
    hits = np.stack(list(results.values()))
    _, draws = bootstrap(hits, labels, np.arange(len(labels)))
    rows = []
    for i, (name, method) in enumerate(keys):
        p, f, n, cost = configs[name]
        row = {
            "method": name,
            "policy": method,
            "grades": cost,
            "selection_counts": " / ".join(
                " ".join(map(str, c)) for c in quotas[p, f][:-1]
            ),
            "score_counts": " ".join(map(str, n)),
            "overlap": np.mean(overlap[name]),
            "accuracy": hits[i].mean(),
        }
        for ref in ("staged_180", "flat_60"):
            j = keys.index((ref, method))
            lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
            row.update(
                {
                    f"vs_{ref}": (hits[i] - hits[j]).mean(),
                    f"low_{ref}": lo,
                    f"high_{ref}": hi,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        result = study()
    print(result.pivot(index="method", columns="policy", values="accuracy"))
    result.to_csv(REPORT / "depth.csv", index=False, float_format="%.8f")
