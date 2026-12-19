"""Recompute confirmation accuracy from public EmbedLLM IDs and frozen domain predictions."""

import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from coldstart.dl_router.staged import (
    STUDY_PLANS,
    allocate,
    decisions,
    outcomes,
    trial_orders,
)


def load_data():
    study = json.loads((ROOT / "reports/dl_extensions_v3/study_ids.json").read_text())
    with np.load(ROOT / "data/processed/embedllm.npz") as f:
        bench = f["benchmark_ids"]
        groups = f["group_ids"]
        grades = f["strict_labels"]
    bank = study["bank"]
    domains = np.searchsorted(np.unique(bench[bank]), bench)
    mass = np.bincount(domains[bank]) / len(bank)
    probe_groups = groups[study["panels"]]
    held = groups[study["queries"]]
    assert not np.intersect1d(probe_groups, held).size
    assert not np.intersect1d(groups[bank], np.r_[probe_groups.ravel(), held]).size
    return study, grades, domains, mass


def route_panel(y, dom, mass, seed):
    n = len(y)
    blocks = [np.flatnonzero(dom == d) for d in range(len(mass))]
    orders, ties = trial_orders(blocks, seed, n * 60, n)
    routes = {}
    for name, plan in (
        ("staged", STUDY_PLANS[n]),
        ("flat", ((n, 60),)),
        ("full", ((n, 200),)),
    ):
        quotas = allocate(mass, plan, "proportional")
        assert sum(m * k for m, k in plan) == n * (200 if name == "full" else 60)
        trials = [
            decisions(y, order, mass, plan, quotas, tie)[1]
            for order, tie in zip(orders, ties)
        ]
        routes[{"flat": "weighted_60", "full": "full_200"}.get(name, name)] = (
            np.concatenate([t["direct"] for t in trials])
        )
        if name != "full":
            routes["single" if name == "staged" else "single_60"] = np.concatenate(
                [t["single"] for t in trials]
            )
    return routes


def replay():
    study, grades, dom, mass = load_data()
    preds = np.array(study["predictions"])
    results = {}
    for name, models in study["models"].items():
        panels = [
            route_panel(grades[np.ix_(models, panel)], dom[panel], mass, seed)
            for seed, panel in zip(study["seeds"], study["panels"])
        ]
        truth = grades[np.ix_(models, study["queries"])]
        results[name] = {
            k: outcomes(np.stack([p[k] for p in panels]), preds, truth).mean()
            for k in panels[0]
        }
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for dataset, values in replay().items():
            print(dataset, " ".join(f"{k}={v:.4%}" for k, v in values.items()))
