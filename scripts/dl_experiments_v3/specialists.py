"""Reserve the last spot for a survivor with a complementary domain strength."""

import numpy as np
import pandas as pd
from finalist_count import (
    REPORT,
    allocate,
    bootstrap,
    datasets,
    decisions,
    outcomes,
    setup,
)
from threadpoolctl import threadpool_limits


def extra_seat(stages, mass, changed, rng=None):
    def reserve(stage, ranked, keep, counts, n):
        take = ranked[:, :keep].copy()
        if stage not in stages:
            return take
        scores = np.take_along_axis(counts / n, ranked[..., None], axis=1)
        covered = scores[:, : keep - 1].max(1, keepdims=True)
        gain = np.maximum(scores[:, keep - 1 :] - covered, 0) @ (mass * (n >= 2))
        # The default last qualifier is first, so wins ties.
        offset = gain.round(12).argmax(1)
        changed[stage].extend(offset > 0)
        if rng is not None:
            offset = np.where(
                offset > 0, rng.integers(1, gain.shape[1], len(offset)), 0
            )
        take[:, -1] = ranked[np.arange(len(offset)), keep - 1 + offset]
        return take

    return reserve


def study(name, mass, plan, panels, labels, truth):
    configs = {
        "baseline": (),
        "second": (1,),
        "random_second": (1,),
        "first": (0,),
        "both": (0, 1),
    }
    rates = np.stack([truth[:, labels == d].mean(1) for d in range(len(mass))], 1)
    runs, rows = [], []
    for method, stages in configs.items():
        changed = [[], []]
        rng = np.random.default_rng(2019) if method == "random_second" else None
        reserve = extra_seat(stages, mass, changed, rng) if stages else None
        scores, upper, single = [], [], []
        for y, orders, ties, pred in panels:
            quota = allocate(
                mass, plan, "proportional", np.array(list(map(len, orders[0])))
            )
            trials = [
                decisions(y, order, mass, plan, quota, tie, reserve)
                for order, tie in zip(orders, ties)
            ]
            live = np.concatenate([t[0] for t in trials])
            best = np.take_along_axis(live, rates[live].argmax(1), axis=1)
            upper.append(outcomes(best[None], labels, truth).mean())
            for dest, route in [(scores, "direct"), (single, "single")]:
                r = np.concatenate([t[1][route] for t in trials])
                dest.append(outcomes(r[None], pred, truth)[0])
        runs.append(np.stack(scores))
        rows.append(
            {
                "dataset": name,
                "method": method,
                "accuracy": np.mean(scores),
                "single": np.mean(single),
                "finalist_oracle": np.mean(upper),
                "first_changed": np.mean(changed[0]) if changed[0] else 0,
                "second_changed": np.mean(changed[1]) if changed[1] else 0,
            }
        )
    assert rows[1]["second_changed"] == rows[2]["second_changed"]
    _, draws = bootstrap(np.stack(runs), labels, np.arange(len(labels)))
    for i, row in enumerate(rows):
        for j in (0, 2):
            ref = rows[j]["method"]
            lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
            row.update(
                {
                    f"vs_{ref}": (runs[i] - runs[j]).mean(),
                    f"low_{ref}": lo,
                    f"high_{ref}": hi,
                }
            )
    return rows


if __name__ == "__main__":
    setup("cuda")
    rows = []
    with threadpool_limits(limits=2):
        for data in datasets():
            rows.extend(study(*data))
            print(data[0], rows[-4]["vs_baseline"], flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "specialists.csv", index=False, float_format="%.8f"
    )
