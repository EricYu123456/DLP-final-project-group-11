"""Freeze the two schedules and compare tie resolution on the other study splits."""

import numpy as np
import pandas as pd
from finalists import ART, REPORT, ROOT, Protocol, bootstrap, classify, setup
from local_fit import choose, double_center, learn, text_features, weights
from mixed_text import load_mixed, normalize, predict
from replay_cpu import STUDY_PLANS, allocate, decisions, load_data, trial_orders
from threadpoolctl import threadpool_limits

SPLITS = ("confirmation", "active", "coverage", "novel")
LATE = ((37, 40), (10, 30), (4, 110))
METHODS = ("random", "overall", "mpnet", "linear", "neural", "permuted")


def stems(ids, filename):
    path = ART / filename
    if not path.exists():
        from sentence_transformers import SentenceTransformer

        text = pd.read_csv(
            ROOT / "data/raw/question_order.csv", index_col=0
        ).prompt.loc[ids]
        net = SentenceTransformer(
            "sentence-transformers/all-mpnet-base-v2", device="cuda"
        )
        x = net.encode(
            [normalize(t, False) for t in text], batch_size=64, show_progress_bar=False
        )
        np.savez_compressed(path, ids=ids, x=x)
    with np.load(path) as f:
        assert np.array_equal(f["ids"], ids)
        return f["x"]


def records():
    p = Protocol()
    study, grades, dom, _ = load_data()
    q = np.concatenate([p.study[s] for s in SPLITS])
    ids = p.ids[q]
    bank = study["bank"]
    probes, x = text_features(study)
    assert len(np.unique(p.group[q])) == len(q)
    assert not np.intersect1d(ids, np.r_[probes, bank]).size
    assert np.array_equal(ids[: len(study["queries"])], study["queries"])
    x = np.vstack([x, stems(ids[len(study["queries"]) :], "other_stems.npz")])
    pred = {
        "raw": classify(p.x[q]),
        "stem": predict(load_mixed(), x[-len(ids) :]).argmax(1),
    }
    feats = learn(x, grades[np.ix_(study["training_models"], bank)], dom[bank])
    split = np.repeat(SPLITS, [len(p.study[s]) for s in SPLITS])
    return study, grades, dom, probes, feats, pred, ids, split


def run_plan(study, grades, dom, probes, features, pred, ids, plan):
    bank = study["bank"]
    models = study["models"]["expanded_37" if plan[0][0] == 37 else "audited_13"]
    n_methods = len(features) + 3
    truth = grades[np.ix_(models, ids)]
    mass = np.bincount(dom[bank]) / len(bank)
    quota = allocate(mass, plan, "proportional")
    hits, changed, shared = [], [], []
    for seed, pool in zip(study["seeds"], study["panels"]):
        y = grades[np.ix_(models, pool)]
        lookup = np.searchsorted(probes, pool)
        blocks = [np.flatnonzero(dom[pool] == d) for d in range(5)]
        orders, ties = trial_orders(blocks, seed, 60 * len(models), len(models))
        rng = np.random.default_rng(seed + 26)
        count = np.zeros((len(pred), n_methods, len(ids)))
        changes = np.zeros_like(count)
        ties_seen = np.zeros((len(pred), len(ids)))
        for order, tie in zip(orders, ties):
            live, r = decisions(y, order, mass, plan, quota, tie)
            means = np.stack(
                [
                    y[live[..., None], b[:k]].mean(-1, dtype=float)
                    for b, k in zip(order, quota[-1])
                ],
                -1,
            )
            overall = (means @ mass).round(12)
            for d, k in enumerate(quota[-1]):
                items = order[d][:k]
                top = means[:, :, d] == means[:, :, d].max(1, keepdims=True)
                mask = top.sum(1) > 1
                perm = rng.permutation(k)
                used = np.flatnonzero(
                    np.logical_or.reduce([p == d for p in pred.values()])
                )
                if not len(used):
                    continue
                base = r["direct"][:, d, None]
                selected = np.broadcast_to(
                    base, (n_methods, len(tie), len(used))
                ).copy()
                if mask.any():
                    obs = y[live[mask, ..., None], items].astype(float)
                    delta = double_center(obs)

                    def pick(scores):
                        return choose(
                            np.where(top[mask, ..., None], scores, -np.inf),
                            live[mask],
                            tie[mask],
                        )

                    selected[1, mask] = pick(overall[mask, ..., None])
                    for j, inputs in enumerate(features.values(), 2):
                        # Independently trained projections need not have aligned axes.
                        zs = inputs if isinstance(inputs, list) else [inputs]
                        w = np.mean(
                            [
                                weights(z[lookup[items]], z[len(probes) + used])
                                for z in zs
                            ],
                            axis=0,
                        )
                        selected[j, mask] = pick(delta @ w)
                        if j == n_methods - 2:
                            selected[-1, mask] = pick(delta[..., perm] @ w)
                scores = truth[selected, used].sum(1)
                moves = (selected != base).sum(1)
                for j, p in enumerate(pred.values()):
                    take = p[used] == d
                    count[j][:, used[take]] += scores[:, take]
                    changes[j][:, used[take]] += moves[:, take]
                    ties_seen[j, used[take]] += mask.sum()
        trials = len(orders) * len(ties[0])
        hits.append(count / trials)
        changed.append(changes / trials)
        shared.append(ties_seen / trials)
    return np.stack(hits, 2), np.mean(changed, 0), np.mean(shared, 0)


def study_results():
    study, grades, dom, probes, features, pred, ids, split = records()
    rows = []
    for schedule, plan in (("original", STUDY_PLANS[37]), ("late", LATE)):
        scores, moves, ties = run_plan(
            study, grades, dom, probes, features, pred, ids, plan
        )
        if schedule == "original":
            reference = scores[:, 0]
        for j, view in enumerate(pred):
            for stage in SPLITS:
                use = split == stage
                hits = np.concatenate([scores[j], reference[j, None]], axis=0)[
                    :, :, use
                ]
                _, draws = bootstrap(hits, dom[ids[use]], np.arange(use.sum()))
                for i, method in enumerate(METHODS):
                    row = {
                        "split": stage,
                        "view": view,
                        "schedule": schedule,
                        "method": method,
                        "accuracy": hits[i].mean(),
                        "ties": ties[j, use].mean(),
                        "changed": moves[j, i, use].mean(),
                    }
                    for key, b in (("neural_minus", 4), ("original_minus", -1)):
                        lo, hi = np.quantile(draws[b] - draws[i], [0.025, 0.975])
                        row.update(
                            {
                                key: (hits[b] - hits[i]).mean(),
                                key + "_low": lo,
                                key + "_high": hi,
                            }
                        )
                    rows.append(row)
        print(schedule, "complete", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        result = study_results()
    result.to_csv(REPORT / "transfer_tie.csv", index=False, float_format="%.8f")
