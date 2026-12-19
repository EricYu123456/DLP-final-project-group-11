"""Transfer frozen EmbedLLM finalists and classifiers to other question sources."""

import json

import numpy as np
import pandas as pd
from demo import probabilities
from finalist_count import REPORT, allocate, bootstrap, datasets, decisions, setup
from mixed_text import load_mixed, predict
from replay_cpu import ROOT, load_data, outcomes
from threadpoolctl import threadpool_limits


def unseen():
    study, grades, _, _ = load_data()
    ids = study["models"]["expanded_37"]
    folder = ROOT / "data/processed"
    names = json.loads((folder / "embedllm.json").read_text(encoding="utf-8"))[
        "benchmark_names"
    ]
    with np.load(folder / "embedllm.npz") as f:
        source, groups, x = f["benchmark_ids"], f["group_ids"], f["embeddings"]
    used = np.r_[study["bank"], np.ravel(study["panels"]), study["queries"]]
    q = np.flatnonzero(
        ~np.isin(source, source[used])
        & ~np.isin(groups, groups[used])
        & np.isfinite(grades[ids]).all(0)
    )
    q = q[np.sort(np.unique(groups[q], return_index=True)[1])]
    assert not np.intersect1d(groups[q], groups[used]).size
    return np.array(names)[source[q]], q, x, grades[np.ix_(ids, q)], groups[q]


def frozen_routes():
    _, mass, plan, panels, _, _ = next(d for d in datasets() if d[0] == "expanded_37")
    quota = allocate(mass, plan, "proportional")
    runs = []
    for y, orders, ties, _ in panels:
        trials = [decisions(y, o, mass, plan, quota, t) for o, t in zip(orders, ties)]
        runs.append(
            [np.concatenate([r[0] for r in trials])]
            + [np.concatenate([r[1][k] for r in trials]) for k in ("single", "direct")]
        )
    return tuple(np.stack(v) for v in zip(*runs))


def transfer_hits(single, direct, probs, truth, threshold=0.8):
    pred = probs.argmax(1)
    confident = probs.max(1) >= threshold
    counts = np.bincount(pred, minlength=5)
    shuffled = sum(
        (counts[d] / len(pred)) * outcomes(direct, np.full(len(pred), d), truth)
        for d in range(5)
        if counts[d]
    )
    base = outcomes(single, pred, truth)
    routed = outcomes(direct, pred, truth)
    return {
        "direct": routed,
        "fallback": np.where(confident, routed, base),
        "shuffled": shuffled,
    }


def cross_finalists(live, truth):
    # Pick one finalist per source from the opposite half, never per question.
    halves = np.array_split(np.random.default_rng(2511).permutation(truth.shape[1]), 2)
    hits = np.zeros((*live.shape[:2], truth.shape[1]), dtype=np.float32)
    for train, test in (halves, halves[::-1]):
        acc = truth[:, train].mean(1)[live]
        best = np.take_along_axis(live, acc.argmax(2)[..., None], axis=2)
        hits[..., test] = truth[best, test]
    return hits.mean(1)


def evaluate(source, truth, groups, routes, predictions):
    live, single, direct = routes
    labels = np.unique(source, return_inverse=True)[1]
    base = outcomes(single, labels * 0, truth)
    rows = []
    for name, probs in predictions.items():
        hits = transfer_hits(single, direct, probs, truth)
        for label in [*np.unique(source), "all"]:
            keep = source == label if label != "all" else np.ones(len(labels), bool)
            local = {k: v[:, keep] for k, v in hits.items()}
            if label != "all":
                local["shuffled"] = transfer_hits(
                    single, direct, probs[keep], truth[:, keep]
                )["shuffled"]
                local["cross_finalist"] = cross_finalists(live, truth[:, keep])
            scores = np.stack([base[:, keep], *local.values()])
            _, draws = bootstrap(scores, labels[keep], groups[keep])
            pred = probs[keep].argmax(1)
            for j, method in enumerate(local, 1):
                lo, hi = np.quantile(draws[j] - draws[0], [0.025, 0.975])
                rows.append(
                    {
                        "source": label,
                        "questions": keep.sum(),
                        "classifier": name,
                        "method": method,
                        "accuracy": scores[j].mean(),
                        "single": scores[0].mean(),
                        "gain": (scores[j] - scores[0]).mean(),
                        "low": lo,
                        "high": hi,
                        "low_confidence": (probs[keep].max(1) < 0.8).mean(),
                        "roster_mean": truth[:, keep].mean(),
                        **{f"pred_{d}": (pred == d).mean() for d in range(5)},
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        study, _, dom, _ = load_data()
        source, q, x, truth, groups = unseen()
        predictions = {
            "raw": probabilities(x, study["bank"], dom, x[q]),
            "mixed": predict(load_mixed(), x[q]),
        }
        result = evaluate(source, truth, groups, frozen_routes(), predictions)
    result.to_csv(REPORT / "unseen.csv", index=False, float_format="%.8f")
    print(result[result.method == "direct"].round(4).to_string(index=False))
