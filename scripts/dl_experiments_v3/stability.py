"""Does the selected model's frequency on the other 14 panels predict correctness?"""

import numpy as np
import pandas as pd
from replay_stem_cpu import REPORT, load_data, routes_by_panel
from threadpoolctl import threadpool_limits


def study():
    data, grades, dom, _ = load_data()
    ids = data["queries"]
    models = data["models"]["expanded_37"]
    a = pd.read_csv(REPORT / "stem_probes.csv", index_col=0).sort_index()
    b = pd.read_csv(
        REPORT / "stem_queries.csv", index_col=0, float_precision="round_trip"
    ).loc[ids]
    z = np.vstack([a.to_numpy(), b.iloc[:, :4].to_numpy()]).astype(np.float32)
    p = b.iloc[:, 4:].to_numpy()
    selections = []
    for routes, single, _ in routes_by_panel(
        data, grades, dom, a.index.to_numpy(), z, p
    ):
        selections.append(
            (routes[3].astype(np.int16), routes[1].astype(np.int16), single)
        )
    truth = grades[np.ix_(models, ids)].astype(np.int8)
    q = np.arange(len(ids))
    n = len(models)

    def count(chosen):
        return np.bincount(
            (chosen * len(ids) + q).ravel(), minlength=n * len(ids)
        ).reshape(n, -1)

    counts = np.stack([count(r[0].astype(np.int32)) for r in selections])
    total = counts.sum(0)
    panels = np.array(data["panels"])
    # Fixed quarter-width bins. The last one includes a share of exactly 1.
    hist = np.zeros((4, 7))
    distinct = np.zeros((4, len(ids)), dtype=bool)
    cells = np.zeros((2, 2, 5 * n))
    by_panel = []
    gap = []
    for i, (chosen, net, single) in enumerate(selections):
        other = total - counts[i]
        denom = (len(selections) - 1) * len(chosen)
        votes = other[chosen, q]
        group = np.minimum(3, votes * 4 // denom)
        hit = truth[chosen, q]
        delta = hit - truth[single]
        replace = chosen != net
        benefit = hit - truth[net, q]
        gap.append(delta.mean(1))
        for j, v in enumerate(
            [None, votes / denom, hit, delta, replace, benefit > 0, benefit < 0]
        ):
            hist[:, j] += np.bincount(
                group.ravel(), weights=None if v is None else v.ravel(), minlength=4
            )
        for g in range(4):
            distinct[g] |= (group == g).any(0)
        key = (group >= 2) * (5 * n) + p.argmax(1) * n + chosen
        cells[0] += np.bincount(key.ravel(), minlength=10 * n).reshape(2, -1)
        cells[1] += np.bincount(
            key.ravel(), weights=hit.ravel(), minlength=10 * n
        ).reshape(2, -1)
        by_panel.append(
            dict(
                seed=data["seeds"][i],
                overlap=np.isin(panels[i], np.delete(panels, i, axis=0)).mean(),
                accuracy=hit.mean(),
                gain=delta.mean(),
                win=(gap[-1] > 0).mean(),
                loss=(gap[-1] < 0).mean(),
            )
        )
    rows = []
    for i, (size, votes, hit, delta, changed, saved, lost) in enumerate(hist):
        rows.append(
            dict(
                lower=i / 4,
                upper=(i + 1) / 4,
                decisions=int(size),
                share=size / hist[:, 0].sum(),
                distinct_queries=distinct[i].sum(),
                mean_support=votes / size,
                accuracy=hit / size,
                vs_single=delta / size,
                overrides=int(changed),
                saved=int(saved),
                lost=int(lost),
                gain_given_override=(saved - lost) / changed,
                overall_contribution=(saved - lost) / hist[:, 0].sum(),
            )
        )
    assert hist[:, 0].sum() == counts.sum()
    keep = cells[0].min(0) > 0
    weights = cells[0][:, keep].sum(0)
    rates = cells[1][:, keep] / cells[0][:, keep]
    gap = np.stack(gap)
    summary = dict(
        shared_cells=keep.sum(),
        coverage=weights.sum() / cells[0].sum(),
        low=np.average(rates[0], weights=weights),
        high=np.average(rates[1], weights=weights),
        p10=np.quantile(gap, 0.1),
        median=np.median(gap),
        p90=np.quantile(gap, 0.9),
        win=(gap > 0).mean(),
        loss=(gap < 0).mean(),
        between=gap.mean(1).var(),
        within=gap.var(1).mean(),
        overlap=np.mean([r["overlap"] for r in by_panel]),
    )
    for name, frame in [
        ("stability", rows),
        ("stability_summary", [summary]),
        ("stability_panels", by_panel),
    ]:
        df = pd.DataFrame(frame)
        df.to_csv(REPORT / (name + ".csv"), index=False, float_format="%.8f")
        if name != "stability_panels":
            print(df.round(6).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        study()
