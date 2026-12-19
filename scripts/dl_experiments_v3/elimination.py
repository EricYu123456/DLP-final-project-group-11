"""Spend a fixed grading budget on progressively fewer candidates."""

import numpy as np
import pandas as pd
from select_probes import (
    ART,
    REPORT,
    ROOT,
    Protocol,
    bootstrap,
    input_context,
    orders,
    setup,
    test_rosters,
)
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.staged import PLANS, race

SELECTORS = ("random", "linear", "neural")


def simulate(p, y, budget):
    mass = np.bincount(p.dom[p.bank("study")]) / len(p.bank("study"))
    plan = PLANS[budget]
    assert sum(size * extra for size, extra in plan) == budget
    with np.load(ART / "sparse_scores.npz") as f:
        ids = f["ids"]
        assert np.array_equal(ids, np.unique(p.study["panels"]))
        scores = {s: f[s] for s in ("linear", "neural")}
    runs = {}
    for seed, pool in zip(p.study["seeds"], p.study["panels"]):
        p.check(pool, p.study["confirmation"], p.study["coverage"])
        ranked = dict(orders(p, pool, seed, ids, scores))
        rng = np.random.default_rng(seed + budget)
        tie = rng.random((len(ranked["random"]), 32, 3, len(y)))
        for selector in SELECTORS:
            for rule in ("uniform", "weighted", "early_equal"):
                schedule = ((len(y), budget // len(y)),) if rule == "uniform" else plan
                traces = [
                    race(y, order, mass, schedule, rule, tie[i])
                    for i, order in enumerate(ranked[selector])
                ]
                runs.setdefault((selector, rule), []).append(np.mean(traces, axis=0))
    return {key: np.stack(history) for key, history in runs.items()}


def study(p):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    _, _, y = next(pool for pool in pools if pool[0] == "expanded_37")
    rows = []
    for budget in PLANS:
        runs = simulate(p, y, budget)
        methods = list(runs)
        for stage in ("confirmation", "coverage"):
            q = p.study[stage]
            truth = y[:, q]
            assert np.isfinite(truth).all()
            best = truth.mean(1, dtype=float).argmax()
            hits = np.stack([r[:, -1] @ truth for r in runs.values()])
            _, boot = bootstrap(hits, p.dom[q], p.group[q])
            for i, (selector, rule) in enumerate(methods):
                survival = runs[selector, rule][:, :, best].mean(0)
                refs = [(selector, "uniform")]
                if selector != "random":
                    refs.append(("random", rule))
                if rule == "early_equal":
                    refs.append((selector, "weighted"))
                for ref in refs:
                    j = methods.index(ref)
                    low, high = np.quantile(boot[i] - boot[j], [0.025, 0.975])
                    rows.append(
                        {
                            "budget": budget,
                            "split": stage,
                            "selector": selector,
                            "rule": rule,
                            "ref_selector": ref[0],
                            "ref_rule": ref[1],
                            "micro": hits[i].mean(),
                            "gain": (hits[i] - hits[j]).mean(),
                            "low": low,
                            "high": high,
                            "survive_first": survival[0] if rule != "uniform" else None,
                            "survive_second": survival[1]
                            if rule != "uniform"
                            else None,
                            "picked_best": survival[-1],
                        }
                    )
    pd.DataFrame(rows).to_csv(
        REPORT / "elimination.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        study(Protocol())
