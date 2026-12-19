"""Separate changes of the predicted domain, tie resolution and overriding a winner."""

import numpy as np
import pandas as pd
from finalist_count import REPORT, bootstrap, datasets, setup
from mixed_text import ART, ROOT, load_data, load_mixed, predict
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.stem import finalists, shuffle


def panel_outcomes(inputs, prob, truth, labels):
    live, means, single = inputs
    pred = prob.argmax(1)
    # The candidate axis is already sorted by the original random priority.
    first = means[:, :, pred]
    top = first == first.max(1, keepdims=True)
    weighted = (means @ prob.T).round(12)
    choices = [
        first.argmax(1),
        np.where(top, weighted, -np.inf).argmax(1),
        weighted.argmax(1),
    ]
    hits = [truth[single].mean(0)]
    moves = []
    for idx in choices:
        route = np.take_along_axis(live, idx, 1)
        hits.append(truth[route, np.arange(len(pred))].mean(0))
        moves.append((idx != choices[0]).mean())
    for idx in choices[1:]:
        route = np.take_along_axis(live, idx, 1)
        hits.extend(
            [shuffle(route, pred, truth), shuffle(route, labels * 5 + pred, truth)]
        )
    return np.stack(hits), moves, (choices[2] != choices[1]).mean()


def study_view(view, probs, mass, inputs, truth, labels):
    rows = []
    for prior, p in (("original", probs), ("adjusted", probs * np.sqrt(mass))):
        p = p / p.sum(1, keepdims=True)
        d = p.argmax(1)
        result = [panel_outcomes(i, p, truth, labels) for i in inputs]
        hits = np.stack([v[0] for v in result], 1)
        moves = np.mean([v[1] for v in result], 0)
        _, draws = bootstrap(hits, labels, np.arange(len(labels)))
        for i, method in enumerate(("hard", "tie", "soft"), 1):
            row = dict(
                view=view,
                prior=prior,
                method=method,
                accuracy=hits[i].mean(),
                classification=(d == labels).mean(),
                changed_class=(d != probs.argmax(1)).mean(),
                changed_route=moves[i - 1],
                override=np.mean([v[2] for v in result]) if i == 3 else 0,
            )
            refs = {"hard": 1, "single": 0, "previous": max(i - 1, 1)}
            if i > 1:
                refs.update(shuffle_pred=i * 2, shuffle_both=i * 2 + 1)
            for key, j in refs.items():
                lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
                row.update(
                    {
                        key + "_gain": (hits[i] - hits[j]).mean(),
                        key + "_low": lo,
                        key + "_high": hi,
                    }
                )
            for correct, tag in ((True, "correct"), (False, "wrong")):
                row[tag + "_contribution"] = (
                    (hits[i] - hits[max(i - 1, 1)]) * ((d == labels) == correct)
                ).mean()
            rows.append(row)
    return rows


def main():
    study, _, _, _ = load_data()
    _, mass, plan, panels, labels, truth = next(
        d for d in datasets() if d[0] == "expanded_37"
    )
    inputs = [finalists(panel, mass, plan) for panel in panels]
    nets = load_mixed()
    with np.load(ROOT / "data/processed/embedllm.npz") as f:
        raw = f["embeddings"][study["queries"]]
    stem = np.load(ART / "text_stem.npy")[len(study["bank"]) :]
    rows = []
    for view, x in (("stem", stem), ("raw", raw)):
        rows.extend(
            study_view(
                view, predict(nets, x).astype(float), mass, inputs, truth, labels
            )
        )
    df = pd.DataFrame(rows)
    print(
        df[
            [
                "view",
                "prior",
                "method",
                "accuracy",
                "override",
                "hard_gain",
                "previous_gain",
            ]
        ].to_string(index=False)
    )
    df.to_csv(REPORT / "soft_domain.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        main()
