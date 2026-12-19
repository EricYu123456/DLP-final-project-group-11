"""Compare switch features and separate ranking, acceptance and nomination losses."""

import numpy as np
import pandas as pd
from challenge import outcomes, panel_features, rank_at_count, simulations, train
from finalist_count import REPORT, bootstrap, datasets, setup
from threadpoolctl import threadpool_limits


def hindsight(live, winner, expert, count, select, score):
    """Diagnostic using query labels. Return totals, not deployment decisions."""
    d = np.arange(winner.shape[1])
    gain = select[expert, d] - select[winner, d]
    ranked = rank_at_count(gain, winner != expert, count)
    base = score[winner, d]
    delta = score[expert, d] - base
    best = select[live] == select[live].max(1, keepdims=True)
    return np.array(
        [
            (base + ranked * delta).sum(1).mean(),
            (base + (gain > 0) * delta).sum(1).mean(),
            ((score[live] * best).sum(1) / best.sum(1)).sum(1).mean(),
        ]
    )


def diagnostics(live, winner, expert, count, pred, truth, seed):
    rng = np.random.default_rng(seed)
    halves = np.zeros((2, len(truth), winner.shape[1]))
    for d in np.unique(pred):
        indices = rng.permutation(np.flatnonzero(pred == d))
        for i, part in enumerate(np.array_split(indices, 2)):
            halves[i, :, d] = truth[:, part].sum(1)
    total = halves.sum(0)
    args = live, winner, expert, count
    upper = hindsight(*args, total, total)
    cross = hindsight(*args, *halves) + hindsight(*args, *halves[::-1])
    return np.r_[upper, cross] / len(pred)


def study(nets, dataset, mass, plan, panels, labels, truth):
    hits, switches, limits = [], [], []
    for i, (y, orders, ties, pred) in enumerate(panels):
        live, routes, x, _ = panel_features(y, orders, ties, mass, plan)
        winner, expert = routes["single"], routes["direct"]
        selected = [np.where(net(x)[0] > 0, expert, winner) for net in nets.values()]
        traffic = np.bincount(pred, minlength=len(mass)) / len(pred)
        hits.append(outcomes(np.stack(selected), pred, truth))
        switches.append([(v != winner).mean(0) @ traffic for v in selected])
        count = (selected[0] != winner).sum(0)
        limits.append(diagnostics(live, winner, expert, count, pred, truth, 18300 + i))
    values = np.stack(hits, axis=1)
    _, scores = bootstrap(values, labels, np.arange(len(labels)))
    rows = []
    for j, method in enumerate(nets):
        lo, hi = np.quantile(scores[j] - scores[0], [0.025, 0.975])
        rows.append(
            {
                "dataset": dataset,
                "features": method,
                "accuracy": values[j].mean(),
                "switch_rate": np.mean(switches, axis=0)[j],
                "vs_full": (values[j] - values[0]).mean(),
                "low": lo,
                "high": hi,
            }
        )
    names = ["matched", "either", "finalists"]
    summary = dict(zip(names + ["cross_" + k for k in names], np.mean(limits, axis=0)))
    assert rows[0]["accuracy"] <= summary["matched"] + 1e-10
    assert (
        summary["matched"] <= summary["either"] + 1e-10 <= summary["finalists"] + 2e-10
    )
    return rows, {"dataset": dataset, "neural": rows[0]["accuracy"], **summary}


if __name__ == "__main__":
    setup("cuda")
    rows, limits = [], []
    with threadpool_limits(limits=2):
        samples = simulations()
        nets = {
            "all": train(samples),
            "schedule": train(samples, slice(5, None)),
            "grades": train(samples, slice(5)),
        }
        for data in datasets():
            results, bound = study(nets, *data)
            rows.extend(results)
            limits.append(bound)
            print(bound, flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "switch_inputs.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(limits).to_csv(
        REPORT / "switch_limits.csv", index=False, float_format="%.8f"
    )
