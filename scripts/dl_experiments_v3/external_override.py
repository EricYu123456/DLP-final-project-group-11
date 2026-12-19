"""Test probability-based overrides with two finalists and external classifiers."""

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
from finalist_count import bootstrap
from scipy.special import softmax
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.stem import finalists, override, shuffle


def evaluate(inputs, p, labels, truth, fixed_pred=None):
    live, means, single = inputs
    pred = p.argmax(1) if fixed_pred is None else fixed_pred
    first = means[:, :, pred]
    top = first == first.max(1, keepdims=True)
    take, winner = override(means, top, p)
    hard = np.take_along_axis(live, first.argmax(1), 1)
    choice = np.where(take, np.take_along_axis(live, winner, 1), hard)
    q = np.arange(len(labels))
    known = np.take_along_axis(live, means[:, :, labels].argmax(1), 1)
    hit = truth[choice, q]
    diff = hit.astype(float) - truth[hard, q]
    scores = np.stack(
        [
            hit.mean(0),
            truth[hard, q].mean(0),
            truth[single].mean(0),
            truth[known, q].mean(0),
            shuffle(choice, labels * p.shape[1] + pred, truth),
        ]
    )
    stats = dict(
        classification=(pred == labels).mean(),
        confidence=p.max(1).mean(),
        nll=-np.log(p[q, labels]).mean(),
        override=take.mean(),
        to_single=(take & (choice == single[:, None])).mean(),
        saved=(diff > 0).mean(),
        lost=(diff < 0).mean(),
        correct=(diff * (pred == labels)).mean(),
        wrong=(diff * (pred != labels)).mean(),
    )
    return scores, stats


def panel_inputs(seed, panel, y, dom, mass, plan):
    blocks = [panel[dom[panel] == d] for d in range(len(mass))]
    rng = np.random.default_rng(seed)
    orders, ties = [], []
    for _ in range(16):
        orders.append([rng.permutation(b) for b in blocks])
        ties.append(rng.random((32, 3, len(y))))
    return finalists((y, orders, ties, None), mass, plan)


def study(name, reader):
    models, _, x, _, dom, y, query, _, labels, truth, orders = reader()
    n = len(models)
    mass = np.bincount(dom) / len(dom)
    plan = ((n, 20), ((n + 2) // 3, 100), (2, 50))
    results = {"neural": [], "linear": []}
    for seed, panel in sample_orders(dom, orders).items():
        inputs = panel_inputs(seed, panel, y, dom, mass, plan)
        logits = classifiers(11, x[panel], dom[panel], query, return_logits=True)
        for model, z in logits.items():
            results[model].append(
                evaluate(inputs, softmax(z.astype(float), axis=1), labels, truth)
            )
    return summarize(name, results, labels)


def summarize(name, results, labels):
    hits = np.stack([np.stack([r[0] for r in data], 1) for data in results.values()])
    _, draws = bootstrap(
        hits.reshape(-1, *hits.shape[2:]), labels, np.arange(len(labels))
    )
    draws = draws.reshape(len(hits), hits.shape[1], -1)
    gain = hits[:, 0] - hits[:, 1]
    dist = draws[:, 0] - draws[:, 1]
    rows = []
    for i, (model, records) in enumerate(results.items()):
        row = dict(
            dataset=name,
            model=model,
            accuracy=hits[i, 0].mean(),
            **pd.DataFrame([r[1] for r in records]).mean().to_dict(),
        )
        for j, key in enumerate(("hard", "single", "known", "shuffled"), 1):
            lo, hi = np.quantile(draws[i, 0] - draws[i, j], [0.025, 0.975])
            row.update(
                {
                    key: hits[i, j].mean(),
                    key + "_gain": (hits[i, 0] - hits[i, j]).mean(),
                    key + "_low": lo,
                    key + "_high": hi,
                }
            )
        lo, hi = np.quantile(dist[i] - dist[1], [0.025, 0.975])
        row.update(
            vs_linear_gain=(gain[i] - gain[1]).mean(),
            vs_linear_low=lo,
            vs_linear_high=hi,
        )
        rows.append(row)
    return rows


if __name__ == "__main__":
    setup("cuda")
    rows = []
    with threadpool_limits(limits=2):
        for name, reader in (
            ("LLMRouterBench", llmrouterbench),
            ("xRouteBench", xroutebench),
        ):
            rows.extend(study(name, reader))
    pd.DataFrame(rows).to_csv(
        REPORT / "external_override.csv", index=False, float_format="%.8f"
    )
