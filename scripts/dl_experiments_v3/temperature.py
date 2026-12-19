"""Fit one temperature on out-of-fold probes and keep hard routing constant."""

import numpy as np
import pandas as pd
from external_override import (
    REPORT,
    bootstrap,
    classifiers,
    evaluate,
    override,
    panel_inputs,
    sample_orders,
    setup,
    xroutebench,
)
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


def temperatures(x, dom):
    oof = {}
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=3801)
    for tr, va in splitter.split(x, dom):
        for key, z in classifiers(
            11, x[tr], dom[tr], x[va], return_logits=True
        ).items():
            if key not in oof:
                oof[key] = np.empty((len(dom), z.shape[1]))
            oof[key][va] = z

    def fit(logits):
        def loss(t):
            return -log_softmax(logits / t, axis=1)[np.arange(len(dom)), dom].mean()

        return minimize_scalar(loss, bounds=(0.05, 20), method="bounded").x

    return {k: fit(v) for k, v in oof.items()}


def changed(inputs, probs, labels, truth):
    live, means, _ = inputs
    first = means[:, :, probs[0].argmax(1)]
    top = first == first.max(1, keepdims=True)
    hard = first.argmax(1)
    take = [override(means, top, p)[0] for p in probs[:2]]
    # Two finalists: an override always selects the other one.
    q = np.arange(len(labels))

    def hit(c):
        return truth[np.take_along_axis(live, c, 1), q].astype(float)

    delta = hit(1 - hard) - hit(hard)
    stats = {}
    for name, use, diff in (
        ("added", take[1] & ~take[0], delta),
        ("removed", take[0] & ~take[1], -delta),
    ):
        stats.update(
            {
                name: use.mean(),
                name + "_saved": (use & (diff > 0)).mean(),
                name + "_lost": (use & (diff < 0)).mean(),
            }
        )
    return stats


def main():
    models, _, x, _, dom, y, query, _, labels, truth, orders = xroutebench()
    mass = np.bincount(dom) / len(dom)
    n = len(models)
    plan = ((n, 20), ((n + 2) // 3, 100), (2, 50))
    details = []
    scores = {"neural": [], "linear": []}
    for seed, panel in sample_orders(dom, orders).items():
        inputs = panel_inputs(seed, panel, y, dom, mass, plan)
        temps = temperatures(x[panel], dom[panel])
        for model, z in classifiers(
            11, x[panel], dom[panel], query, return_logits=True
        ).items():
            z = z.astype(float)
            base = softmax(z, axis=1)
            p = softmax(z / temps[model], axis=1)
            pred = base.argmax(1)
            assert np.array_equal(pred, p.argmax(1))
            q = np.arange(len(pred))
            prior = np.broadcast_to(mass, p.shape).copy()
            prior[q, pred] = 0
            prior *= (1 - p.max(1, keepdims=True)) / prior.sum(1, keepdims=True)
            prior[q, pred] = p.max(1)
            probs = [base, p, prior]
            row = dict(
                seed=seed,
                model=model,
                temperature=temps[model],
                overtake=(prior.argmax(1) != pred).mean(),
                **changed(inputs, probs, labels, truth),
            )
            runs = []
            for key, prob in zip(("base", "calibrated", "prior"), probs):
                hits, stats = evaluate(inputs, prob, labels, truth, pred)
                for k in ("nll", "override", "to_single"):
                    row[key + "_" + k] = stats[k]
                row[key + "_accuracy"] = hits[0].mean()
                runs.append(hits[0])
            assert np.isclose(
                (runs[1] - runs[0]).mean(),
                row["added_saved"]
                + row["removed_saved"]
                - row["added_lost"]
                - row["removed_lost"],
            )
            scores[model].append(np.stack(runs))
            details.append(row)
        print(seed, temps, flush=True)
    details = pd.DataFrame(details)
    rows = []
    for model, v in scores.items():
        hits = np.stack(v, 1)
        _, draws = bootstrap(hits, labels, np.arange(len(labels)))
        row = dict(
            model=model,
            **details[details.model == model]
            .drop(columns=["seed", "model"])
            .mean()
            .to_dict(),
        )
        for key, j in (("base", 0), ("prior", 2)):
            lo, hi = np.quantile(draws[1] - draws[j], [0.025, 0.975])
            row.update(
                {
                    key + "_gain": (hits[1] - hits[j]).mean(),
                    key + "_low": lo,
                    key + "_high": hi,
                }
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        REPORT / "temperature.csv", index=False, float_format="%.8f"
    )
    details.to_csv(REPORT / "temperature_panels.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        main()
