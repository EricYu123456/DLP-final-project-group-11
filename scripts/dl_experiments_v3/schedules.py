"""Equal-budget comparisons with a fixed number of finalists."""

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


def two_stage(n, k, budget, target, cap=200):
    choices = []
    for initial in range(5, budget // n + 1):
        extra, rem = divmod(budget - n * initial, k)
        depth = initial + extra
        if not rem and depth <= cap:
            choices.append((abs(depth - target), initial, extra))
    _, initial, extra = min(choices)
    return ((n, initial), (k, extra))


def schedules(plan):
    n, k = plan[0][0], plan[-1][0]
    budget = sum(m * count for m, count in plan)
    depth = sum(count for _, count in plan)
    return {
        "original": plan,
        "flat_top": ((n, 60), (k, 0)),
        "two_stage": two_stage(n, k, budget, depth),
        "no_last": (*plan[:-1], (k, 0)),
    }


def evaluate(configs, name, mass, panels, labels, truth, reference="original"):
    rows, scores = [], []
    for method, plan in configs.items():
        cap = np.array(list(map(len, panels[0][1][0])))
        quota = allocate(mass, plan, "proportional", cap)
        results = []
        for y, orders, ties, pred in panels:
            trials = []
            for order, tie in zip(orders, ties):
                if method == "flat_top":
                    # Preserve the one-stage tie choice when truncating the roster.
                    tie = np.repeat(tie[:, -1:], 2, axis=1)
                trials.append(decisions(y, order, mass, plan, quota, tie)[1])
            routes = np.stack(
                [np.concatenate([t[k] for t in trials]) for k in ("direct", "single")]
            )
            results.append(outcomes(routes, pred, truth))
        scores.extend(np.stack(results, axis=1))
        for policy in ("direct", "single"):
            rows.append(
                {
                    "dataset": name,
                    "method": method,
                    "policy": policy,
                    "grades": sum(m * c for m, c in plan),
                    "plan": " ".join(f"{m}x{c}" for m, c in plan),
                    "counts": " ".join(map(str, quota[-1])),
                }
            )
    _, draws = bootstrap(np.stack(scores), labels, np.arange(len(labels)))
    for i, row in enumerate(rows):
        j = 2 * list(configs).index(reference) + i % 2
        lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
        row.update(
            accuracy=scores[i].mean(),
            gain=(scores[i] - scores[j]).mean(),
            low=lo,
            high=hi,
        )
    return rows


if __name__ == "__main__":
    setup("cuda")
    rows = []
    with threadpool_limits(limits=2):
        for name, mass, plan, panels, labels, truth in datasets():
            configs = schedules(plan)
            for method, cfg in configs.items():
                if method != "no_last":
                    assert sum(m * k for m, k in cfg) == 60 * len(truth)
            rows.extend(evaluate(configs, name, mass, panels, labels, truth))
            print(name, configs["two_stage"], flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "schedules.csv", index=False, float_format="%.8f"
    )
