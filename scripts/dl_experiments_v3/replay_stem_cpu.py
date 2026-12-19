"""Replay the question-only router from exported text features on CPU."""

import argparse
import json

import numpy as np
import pandas as pd
from replay_cpu import ROOT, STUDY_PLANS, load_data, trial_orders
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.stem import panel_routes, shuffle

REPORT = ROOT / "reports/dl_extensions_v3"
METHODS = (
    "hard",
    "net",
    "override_only",
    "hybrid",
    "adjusted",
    "single",
    "shuffle_both",
)


def routes_by_panel(study, grades, dom, probes, z, p, plan=STUDY_PLANS[37]):
    models = study["models"]["expanded_37" if plan[0][0] == 37 else "audited_13"]
    mass = np.bincount(dom[study["bank"]]) / len(study["bank"])
    for seed, pool in zip(study["seeds"], study["panels"]):
        y = grades[np.ix_(models, pool)]
        blocks = [np.flatnonzero(dom[pool] == j) for j in range(5)]
        orders, ties = trial_orders(blocks, seed, 60 * len(models), len(models))
        routes, single, tied = panel_routes(
            y,
            orders,
            ties,
            mass,
            plan,
            p,
            z,
            np.searchsorted(probes, pool),
        )
        yield routes, single, tied


def run(data, plan, p, details=None):
    study, grades, dom, probes, features, _, ids, split = data
    models = study["models"]["expanded_37" if plan[0][0] == 37 else "audited_13"]
    truth = grades[np.ix_(models, ids)]
    d = p.argmax(1)
    for routes, single, tied in routes_by_panel(
        study, grades, dom, probes, features["neural"], p, plan
    ):
        if details is not None:
            details.append((routes[3], single, tied, routes[3] != routes[1]))
        hit = [truth[r, np.arange(len(d))] for r in routes]
        shuffled = np.zeros(len(d))
        for s in np.unique(split):
            mask = split == s
            shuffled[mask] = shuffle(
                routes[3][:, mask], (dom[ids] * 5 + d)[mask], truth[:, mask]
            )
        diff = hit[3].astype(float) - hit[1]
        stats = np.stack(
            [
                (routes[1] != routes[3]).mean(0),
                (tied * diff).mean(0),
                ((~tied) * diff).mean(0),
                (diff > 0).mean(0),
                (diff < 0).mean(0),
            ]
        )
        yield (
            np.stack([*[h.mean(0) for h in hit], truth[single].mean(0), shuffled]),
            stats,
        )


def replay(prompt_ids=None):
    study, grades, dom, _ = load_data()
    probes = pd.read_csv(REPORT / "stem_probes.csv", index_col="prompt_id").sort_index()
    queries = pd.read_csv(
        REPORT / "stem_queries.csv", index_col="prompt_id", float_precision="round_trip"
    )
    ids = np.array(study["queries"] if prompt_ids is None else prompt_ids)
    if not np.isin(ids, queries.index).all():
        raise ValueError("Use confirmation IDs, e.g. 30011 17508.")
    selected = queries.loc[ids]
    z = np.vstack([probes.to_numpy(), selected.iloc[:, :4].to_numpy()]).astype(
        np.float32
    )
    p = selected.iloc[:, 4:].to_numpy()
    assert np.array_equal(probes.index, np.unique(study["panels"]))
    data = (
        study,
        grades,
        dom,
        probes.index.to_numpy(),
        {"neural": z},
        None,
        ids,
        np.zeros(len(ids)),
    )
    details = [] if prompt_ids else None
    scores, stats = zip(*run(data, STUDY_PLANS[37], p, details))
    hits = np.mean(scores, axis=0)
    if not prompt_ids:
        return {
            "queries": len(ids),
            "accuracy": dict(zip(METHODS, hits.mean(1).tolist())),
            "override_rate": np.mean(stats, axis=(0, 2))[0],
        }
    models = np.array(study["models"]["expanded_37"])
    chosen, winner, tied, replaced = map(np.concatenate, zip(*details))
    rows = []
    for j, q in enumerate(ids):
        counts = np.bincount(chosen[:, j], minlength=len(models))
        first = chosen[0, j]
        reason = "override" if replaced[0, j] else "tie" if tied[0, j] else "domain"
        rows.append(
            {
                "prompt_id": int(q),
                "first_trial": {
                    "seed": study["seeds"][0],
                    "order": 0,
                    "priority": 0,
                    "reason": reason,
                    "model_id": int(models[first]),
                    "correct": bool(grades[models[first], q]),
                    "single_id": int(models[winner[0]]),
                    "single_correct": bool(grades[models[winner[0]], q]),
                },
                "trials": len(chosen),
                "hybrid_counts": {
                    int(models[i]): int(counts[i]) for i in np.flatnonzero(counts)
                },
                "tie_rate": tied[:, j].mean(),
                "override_rate": replaced[:, j].mean(),
                "hybrid_accuracy": hits[3, j],
                "single_accuracy": hits[5, j],
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-id", nargs="+", type=int)
    with threadpool_limits(limits=2):
        print(json.dumps(replay(parser.parse_args().prompt_id), indent=2))
