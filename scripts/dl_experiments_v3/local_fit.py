"""Test query-level specialization beyond a fixed predicted benchmark."""

import argparse

import numpy as np
import pandas as pd
from finalists import ART, REPORT, ROOT, SEEDS, bootstrap, setup
from mixed_text import load_mixed, normalize, predict
from replay_cpu import STUDY_PLANS, allocate, decisions, load_data, trial_orders
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.stem import double_center, weights
from coldstart.dl_router.stem_projection import project, train_projections


def text_features(study):
    """Stem embeddings in the order training, sorted unique probes, queries."""
    ids = np.unique(study["panels"])
    bank = len(study["bank"])
    raw = np.load(ART / "text_stem.npy")
    path = ART / "text_probes.npy"
    if not path.exists():
        from sentence_transformers import SentenceTransformer

        text = pd.read_csv(
            ROOT / "data/raw/question_order.csv", index_col=0
        ).prompt.loc[ids]
        net = SentenceTransformer(
            "sentence-transformers/all-mpnet-base-v2", device="cuda"
        )
        z = net.encode(
            [normalize(s, False) for s in text], batch_size=64, show_progress_bar=False
        )
        np.save(path, z)
    return ids, np.vstack([raw[:bank], np.load(path), raw[bank:]])


def learn(x, grades, dom):
    n = len(dom)
    nets, target = train_projections(x[:n], grades, dom, SEEDS)
    linear = Ridge(alpha=10).fit(x[:n], target).predict(x)
    return {"mpnet": x[n:], "linear": linear[n:], "neural": project(nets, x)[n:]}


def score_trial(y, live, items, tie, w, perm=None):
    obs = y[live[..., None], items].astype(float)
    residual = double_center(obs)
    if perm is not None:
        residual = residual[..., perm]
    score = obs.mean(-1, keepdims=True) + residual @ w
    return choose(score, live, tie)


def choose(score, live, tie):
    priority = np.take_along_axis(tie[:, -1], live, 1)
    tied = score == score.max(1, keepdims=True)
    return np.take_along_axis(
        live, np.where(tied, priority[..., None], np.inf).argmin(1), 1
    )


def leave_one(z):
    """Recompute the intercept, feature centering and penalty without each item."""
    k = len(z)
    matrix = np.zeros((k, k))
    for i in range(k):
        keep = np.arange(k) != i
        matrix[keep, i] = weights(z[keep], z[i : i + 1])[:, 0]
    return matrix


def scaled(obs, w, loo):
    relative = obs - obs.mean(1, keepdims=True)
    error = (
        (relative - relative.mean(-1, keepdims=True))
        * obs.shape[-1]
        / (obs.shape[-1] - 1)
    )
    adjustment = relative @ loo
    beta = (
        (error * adjustment).sum((1, 2))
        / np.square(adjustment).sum((1, 2)).clip(min=1e-12)
    ).clip(0, 1)
    return obs.mean(-1, keepdims=True) + beta[:, None, None] * (double_center(obs) @ w)


def measure_routes(routes, pred, labels, truth, reference):
    # Conditional shuffle expectation within each true/predicted pair.
    hits = truth[routes, np.arange(len(pred))].mean(0)
    shuffled = np.empty_like(hits, dtype=float)
    varying = 0
    cells = labels * 5 + pred
    for cell in np.unique(cells):
        mask = cells == cell
        choices = routes[:, mask]
        shares = np.bincount(choices.ravel(), minlength=len(truth)) / choices.size
        shuffled[mask] = shares @ truth[:, mask]
        varying += mask.mean() * (choices.min(1) != choices.max(1)).mean()
    return hits, shuffled, (routes != reference).mean(), varying


def replay(study, grades, dom, ids, pred, features, conservative=False):
    models, q = study["models"]["expanded_37"], study["queries"]
    truth = grades[np.ix_(models, q)]
    mass = np.bincount(dom[study["bank"]]) / len(study["bank"])
    plan = STUDY_PLANS[37]
    quotas = allocate(mass, plan, "proportional")
    methods = ["domain", *features, "permuted"]
    if conservative:
        methods = [
            "domain",
            "linear_tie",
            "linear_loo",
            "neural_tie",
            "neural_loo",
            "permuted_loo",
        ]
        features = {k: features[k] for k in ("linear", "neural")}
    tie_rate = []
    results = []
    for seed, pool in zip(study["seeds"], study["panels"]):
        y = grades[np.ix_(models, pool)]
        blocks = [np.flatnonzero(dom[pool] == d) for d in range(5)]
        orders, ties = trial_orders(blocks, seed, 2220, len(y))
        lookup = np.searchsorted(ids, pool)
        rng = np.random.default_rng(seed + 26)
        chosen = np.empty((len(methods), len(orders), len(ties[0]), len(q)), np.int16)
        for i, (order, tie) in enumerate(zip(orders, ties)):
            live, r = decisions(y, order, mass, plan, quotas, tie)
            chosen[0, i] = r["direct"][:, pred]
            tied_share = 0
            for d, k in enumerate(quotas[-1]):
                items = order[d][:k]
                use = np.flatnonzero(pred == d)
                obs = y[live[..., None], items].astype(float)
                base = obs.mean(-1, keepdims=True)
                top = base == base.max(1, keepdims=True)
                tied_share += (top.sum(1) > 1).mean() * len(use) / len(q)
                for j, (method, z) in enumerate(features.items(), 1):
                    support = z[lookup[items]]
                    w = weights(support, z[len(ids) + use])
                    if conservative:
                        loo = leave_one(support)
                        score = np.where(top, double_center(obs) @ w, -np.inf)
                        chosen[2 * j - 1, i][:, use] = choose(score, live, tie)
                        chosen[2 * j, i][:, use] = choose(
                            scaled(obs, w, loo), live, tie
                        )
                        if method == "neural":
                            randomized = obs[..., rng.permutation(k)]
                            chosen[-1, i][:, use] = choose(
                                scaled(randomized, w, loo), live, tie
                            )
                        continue
                    chosen[j, i][:, use] = score_trial(y, live, items, tie, w)
                    if method == "neural":
                        chosen[-1, i][:, use] = score_trial(
                            y, live, items, tie, w, rng.permutation(k)
                        )
            tie_rate.append(tied_share)
        flat = chosen.reshape(len(methods), -1, len(q))
        results.append([measure_routes(v, pred, dom[q], truth, flat[0]) for v in flat])
    hits, shuffle, changed, varying = [
        np.stack([[r[j] for r in panel] for panel in results], 1) for j in range(4)
    ]
    diffs = np.concatenate([hits - shuffle, hits - hits[0]])
    _, draws = bootstrap(diffs, dom[q], np.arange(len(q)))
    rows = []
    for i, method in enumerate(methods):
        row = {
            "method": method,
            "accuracy": hits[i].mean(),
            "shuffled": shuffle[i].mean(),
            "changed": changed[i].mean(),
            "varying": varying[i].mean(),
        }
        if conservative:
            row["tie_rate"] = np.mean(tie_rate)
            for d in np.unique(dom[q]):
                row[f"gain_{d}"] = (hits[i] - hits[0])[:, dom[q] == d].mean()
        for key, j in [("shuffle", i), ("domain", i + len(methods))]:
            lo, hi = np.quantile(draws[j], [0.025, 0.975])
            row.update(
                {f"vs_{key}": diffs[j].mean(), f"low_{key}": lo, f"high_{key}": hi}
            )
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conservative", action="store_true")
    args = parser.parse_args()
    setup("cuda")
    with threadpool_limits(limits=2):
        study, grades, dom, _ = load_data()
        ids, x = text_features(study)
        tr = study["bank"]
        feats = learn(x, grades[np.ix_(study["training_models"], tr)], dom[tr])
        pred = predict(load_mixed(), x[-len(study["queries"]) :]).argmax(1)
        result = replay(study, grades, dom, ids, pred, feats, args.conservative)
    filename = "local_shrinkage.csv" if args.conservative else "local_fit.csv"
    result.to_csv(REPORT / filename, index=False, float_format="%.8f")
    print(result.round(6).to_string(index=False))
