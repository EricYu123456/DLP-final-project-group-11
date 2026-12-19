"""Separate domain allocation from candidate elimination at equal grading cost."""

import numpy as np
import pandas as pd
from elimination import (
    PLANS,
    REPORT,
    ROOT,
    Protocol,
    bootstrap,
    input_context,
    race,
    setup,
    test_rosters,
)
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.staged import allocate, trial_orders


def draws(p, budget, n):
    for seed, pool in zip(p.study["seeds"], p.study["panels"]):
        p.check(pool, p.study["confirmation"], p.study["coverage"])
        blocks = [pool[p.dom[pool] == d] for d in range(5)]
        yield trial_orders(blocks, seed, budget, n)


def evaluate(p, y, budget, configs, pairs, mass, rows):
    methods = list(configs)
    runs = {m: [] for m in methods}
    for panels, ties in draws(p, budget, len(y)):
        for method, (plan, quotas) in configs.items():
            assert sum(n * k for n, k in plan) == budget
            outcomes = [
                race(y, panel, mass, plan, "weighted", priority, quotas=quotas)
                for panel, priority in zip(panels, ties)
            ]
            runs[method].append(np.mean(outcomes, 0))
    for stage in ("confirmation", "coverage"):
        q = p.study[stage]
        truth = y[:, q]
        assert np.isfinite(truth).all()
        best = truth.mean(1).argmax()
        hits = np.stack([np.stack(r)[:, -1] @ truth for r in runs.values()])
        _, boot = bootstrap(hits, p.dom[q], p.group[q])
        macro = np.mean(
            [hits[:, :, p.dom[q] == d].mean((1, 2)) for d in np.unique(p.dom[q])], 0
        )
        for method, reference in pairs:
            i, j = methods.index(method), methods.index(reference)
            lo, hi = np.quantile(boot[i] - boot[j], [0.025, 0.975])
            survival = np.stack(runs[method])[:, :, best].mean(0)
            rows.append(
                {
                    "budget": budget,
                    "split": stage,
                    "method": method,
                    "reference": reference,
                    "micro": hits[i].mean(),
                    "macro": macro[i],
                    "macro_gain": macro[i] - macro[j],
                    "gain": (hits[i] - hits[j]).mean(),
                    "low": lo,
                    "high": hi,
                    "first": survival[0] if len(survival) > 1 else None,
                    "selected": survival[-1],
                }
            )


def study(p):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    _, _, y = next(pool for pool in pools if pool[0] == "expanded_37")
    mass = np.bincount(p.dom[p.bank("study")]) / len(p.bank("study"))
    rows = []
    for budget, plan in PLANS.items():
        flat = ((len(y), budget // len(y)),)
        configs = {
            m: (plan, allocate(mass, plan, m))
            for m in ("balanced", "first", "proportional")
        }
        configs.update(
            {
                f"uniform_{m}": (flat, allocate(mass, flat, m))
                for m in ("balanced", "proportional")
            }
        )
        pairs = [(m, "balanced") for m in configs]
        pairs.extend(
            [
                ("proportional", "first"),
                ("proportional", "uniform_proportional"),
                ("uniform_proportional", "uniform_balanced"),
            ]
        )
        print(budget, configs["proportional"][1], flush=True)
        evaluate(p, y, budget, configs, pairs, mass, rows)
    pd.DataFrame(rows).to_csv(
        REPORT / "allocation.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        study(Protocol())
