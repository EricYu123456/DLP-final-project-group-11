"""Compare staged and full-roster domain routing on four existing study splits."""

import json

import numpy as np
import pandas as pd
from finalists import (
    ART,
    REPORT,
    ROOT,
    Protocol,
    allocate,
    bootstrap,
    classify,
    input_context,
    outcomes,
    replay,
    setup,
    test_rosters,
)
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.staged import STUDY_PLANS


def export_replay(p, rosters, pred):
    study = {
        "models": {name: ids.tolist() for name, ids, _ in rosters},
        "training_models": p.models["train"].tolist(),
        "seeds": p.study["seeds"].tolist(),
        "panels": p.ids[p.study["panels"]].tolist(),
        "bank": p.ids[p.bank("study")].tolist(),
        "queries": p.ids[p.study["confirmation"]].tolist(),
        "predictions": pred.tolist(),
    }
    (REPORT / "study_ids.json").write_text(json.dumps(study), encoding="utf-8")


STAGES = ("confirmation", "coverage", "active", "novel")


def compare(dataset, split, hits, dom, groups, rows, target="staged"):
    methods = list(hits)
    values = np.stack(list(hits.values()))
    macro, micro = bootstrap(values, dom, groups)
    i = methods.index(target)
    for j, name in enumerate(methods):
        diff = values[i] - values[j]
        gains = {f"gain_{d}": diff[:, dom == d].mean() for d in np.unique(dom)}
        low, high = np.quantile(micro[i] - micro[j], [0.025, 0.975])
        ml, mh = np.quantile(macro[i] - macro[j], [0.025, 0.975])
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "questions": len(dom),
                "method": target,
                "reference": name,
                "micro": values[i].mean(),
                "ref_micro": values[j].mean(),
                "gain": diff.mean(),
                "low": low,
                "high": high,
                "macro_gain": np.mean(list(gains.values())),
                "macro_low": ml,
                "macro_high": mh,
                "wins": (diff.mean(1) > 0).sum(),
                **gains,
            }
        )


def route_sets(p, y, mass):
    budget = 60 * len(y)
    plan = STUDY_PLANS[len(y)]
    assert sum(n * k for n, k in plan) == budget
    _, stage = replay(p, y, budget, mass, plan, allocate(mass, plan, "proportional"))
    routes = {"single": stage["single"], "staged": stage["direct"]}
    # Even at 200 questions, use the same permutations and tie priorities.
    for name, k, mode in (
        ("equal_60", 60, "balanced"),
        ("weighted_60", 60, "proportional"),
        ("full_200", 200, "balanced"),
    ):
        flat = ((len(y), k),)
        _, result = replay(p, y, budget, mass, flat, allocate(mass, flat, mode))
        routes[name] = result["direct"]
        if name == "weighted_60":
            routes["single_60"] = result["single"]
    return routes


def study(p):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    bank = p.bank("study")
    mass = np.bincount(p.dom[bank]) / len(bank)
    q = np.concatenate([p.study[k] for k in STAGES])
    p.check(p.study["panels"].ravel(), q)
    p.check(p.development("study"), q)
    pred = classify(p.x[q])
    export_replay(p, pools, pred[: len(p.study["confirmation"])])
    rows, shift = [], []
    for dataset, ids, y in pools:
        routes = route_sets(p, y, mass)
        np.savez_compressed(ART / f"routes_{dataset}.npz", ids=ids, **routes)
        for stage in STAGES:
            use = np.isin(q, p.study[stage])
            truth = y[:, q[use]]
            assert np.isfinite(truth).all()
            dom = p.dom[q[use]]
            hits = {key: outcomes(r, pred[use], truth) for key, r in routes.items()}
            compare(dataset, stage, hits, dom, p.group[q[use]], rows)
            if stage == "confirmation":
                gain = hits["staged"] - hits["single"]
                effect = np.array([gain[:, dom == j].mean() for j in range(5)])
                for target in STAGES:
                    weights = np.bincount(p.dom[p.study[target]], minlength=5)
                    shift.append(
                        {
                            "dataset": dataset,
                            "target": target,
                            "standardized_gain": np.average(effect, weights=weights),
                        }
                    )
        print(dataset, "complete", flush=True)
    pd.DataFrame(rows).to_csv(REPORT / "transfer.csv", index=False, float_format="%.8f")
    pd.DataFrame(shift).to_csv(
        REPORT / "domain_mix.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        study(Protocol())
