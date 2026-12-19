"""Route among survivors using only their already paid-for probe responses."""

import numpy as np
import pandas as pd
import torch
from allocation import (
    PLANS,
    REPORT,
    ROOT,
    Protocol,
    allocate,
    bootstrap,
    draws,
    input_context,
    setup,
    test_rosters,
)
from switch_study import ART, SEEDS
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.domain_reliability import domain_net
from coldstart.dl_router.staged import decisions, outcomes


@torch.no_grad()
def classify(x):
    net = domain_net().eval()
    predictions = []
    for seed in SEEDS:
        net.load_state_dict(
            torch.load(ART / f"domain_{seed}.pt", map_location="cpu", weights_only=True)
        )
        predictions.append(net(torch.as_tensor(x)).softmax(-1))
    return torch.stack(predictions).mean(0).argmax(-1).numpy()


def replay(p, y, budget, mass, plan, quotas):
    all_live, all_routes = [], []
    for panels, ties in draws(p, budget, len(y)):
        trials = [
            decisions(y, panel, mass, plan, quotas, tie)
            for panel, tie in zip(panels, ties)
        ]
        all_live.append(np.concatenate([live for live, _ in trials]))
        all_routes.append(
            {m: np.concatenate([r[m] for _, r in trials]) for m in trials[0][1]}
        )
    return np.stack(all_live), {
        m: np.stack([r[m] for r in all_routes]) for m in all_routes[0]
    }


def report(cond, live, routes, truth, dom, groups, pred, rows):
    # Hindsight domain winners are diagnostics only, computed after routing.
    present = np.unique(dom)
    rates = np.zeros((len(truth), 5))
    for d in present:
        rates[:, d] = truth[:, dom == d].mean(1, dtype=float)
    upper = np.take_along_axis(live, rates[live].argmax(2), axis=2)
    methods = {m: outcomes(r, pred, truth) for m, r in routes.items()}
    methods["known_domain"] = outcomes(routes["direct"], dom, truth)
    methods["finalist_oracle"] = outcomes(upper, dom, truth)
    best = rates.argmax(0)[dom]
    methods["pool_oracle"] = np.broadcast_to(
        truth[best, np.arange(len(dom))], methods["single"].shape
    )
    hits = np.stack(list(methods.values()))
    macro, micro = bootstrap(hits, dom, groups)
    for i, name in enumerate(methods):
        gap = hits[i] - methods["single"]
        effects = [gap[:, dom == d].mean() for d in present]
        row = {
            **cond,
            "method": name,
            "micro": hits[i].mean(),
            "gain": gap.mean(),
            "macro": np.mean([hits[i][:, dom == d].mean() for d in present]),
            "macro_gain": np.mean(effects),
            **{f"gain_{d}": v for d, v in zip(present, effects)},
        }
        if not name.endswith("oracle"):
            for metric, draws_ in (("micro", micro), ("macro", macro)):
                row[metric + "_low"], row[metric + "_high"] = np.quantile(
                    draws_[i] - draws_[0], [0.025, 0.975]
                )
        rows.append(row)


def study(p):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    _, _, y = next(pool for pool in pools if pool[0] == "expanded_37")
    bank = p.bank("study")
    mass = np.bincount(p.dom[bank]) / len(bank)
    queries = {stage: p.study[stage] for stage in ("confirmation", "coverage")}
    preds = {stage: classify(p.x[q]) for stage, q in queries.items()}
    rows = []
    for budget, plan in PLANS.items():
        quotas = allocate(mass, plan, "proportional")
        live, routes = replay(p, y, budget, mass, plan, quotas)
        for stage, q in queries.items():
            report(
                {"budget": budget, "split": stage},
                live,
                routes,
                y[:, q],
                p.dom[q],
                p.group[q],
                preds[stage],
                rows,
            )
    pd.DataFrame(rows).to_csv(
        REPORT / "finalists.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        study(Protocol())
