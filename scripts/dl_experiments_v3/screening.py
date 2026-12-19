"""Fit the first cut only. Later rounds retain the weighted elimination rule."""

import numpy as np
import pandas as pd
import torch
from elimination import PLANS, race
from switch_study import (
    ART,
    REPORT,
    ROOT,
    SEEDS,
    Protocol,
    bootstrap,
    gpu,
    input_context,
    setup,
    test_rosters,
)
from threadpoolctl import threadpool_limits
from torch import nn


def features(obs):
    # [..., candidate, domain, question]. Keep information about *which*
    # questions were correct, even when two candidates tie in every domain.
    peer = obs.mean(-3, keepdim=True)
    relative = obs - peer
    difficulty = peer.mean(-1, keepdim=True) - peer
    return torch.cat(
        (obs.mean(-1), relative.mean(-1), (relative * difficulty).mean(-1)), -1
    )


def episodes(y, dom, count, seed):
    rng = np.random.default_rng(seed)
    n = 4096
    rows = gpu(rng.random((n, len(y))).argsort(1)[:, :37])
    samples = []
    for d in range(5):
        idx = np.flatnonzero(dom == d)
        # Sampling a few columns without replacement, once per simulated roster.
        samples.append(
            np.stack([rng.choice(idx, count, replace=False) for _ in range(n)])
        )
    obs = y[rows[:, :, None, None], gpu(np.stack(samples, axis=1))[:, None]]
    sizes = gpu(np.bincount(dom)).float()
    totals = torch.stack([y[:, dom == d].sum(1) for d in range(5)], -1)
    remaining = (totals[rows] - obs.sum(-1)) / (sizes - count)
    target = (remaining * (sizes / sizes.sum())).sum(-1)
    return features(obs), target - target.mean(1, keepdim=True)


def fit(y, dom, count, seed):
    torch.manual_seed(seed)
    x, target = episodes(y, dom, count, seed)
    models = {
        "linear": nn.Linear(15, 1).cuda(),
        "neural": nn.Sequential(
            nn.Linear(15, 32), nn.GELU(), nn.Dropout(0.15), nn.Linear(32, 1)
        ).cuda(),
    }
    opt = torch.optim.AdamW(
        [v for net in models.values() for v in net.parameters()], lr=0.004
    )
    for _ in range(500):
        ix = torch.randint(len(x), (64,), device=x.device)
        opt.zero_grad(set_to_none=True)
        for net in models.values():
            err = net(x[ix]).squeeze(-1) - target[ix]
            (err.square() * target[ix].softmax(1)).sum(1).mean().backward()
        opt.step()
    torch.save(
        {key: model.state_dict() for key, model in models.items()},
        ART / f"screen_{count * 5}_{seed}.pt",
    )
    return {name: net.eval().cpu() for name, net in models.items()}


@torch.no_grad()
def simulate(p, y, mass, budget, models):
    plan = PLANS[budget]
    count = plan[0][1] // 5
    runs = {key: [] for key in ("weighted", "linear", "neural", "tie_neural")}
    for seed, support in zip(p.study["seeds"], p.study["panels"]):
        p.check(support, p.study["confirmation"], p.study["coverage"])
        rng = np.random.default_rng(seed)
        blocks = [support[p.dom[support] == d] for d in range(5)]
        panels = np.array([[rng.permutation(b) for b in blocks] for _ in range(16)])
        tie = np.random.default_rng(seed + budget).random((16, 32, 3, len(y)))
        x = features(
            torch.tensor(y[:, panels[:, :, :count]].transpose(1, 0, 2, 3)).float()
        )
        preds = {
            key: np.mean([net[key](x).squeeze(-1).numpy() for net in models], 0)
            for key in models[0]
        }
        for name, history in runs.items():
            first = preds.get(name.removeprefix("tie_"), [None] * len(panels))
            traces = [
                race(
                    y,
                    order,
                    mass,
                    plan,
                    "weighted",
                    tie[i],
                    first[i],
                    name == "tie_neural",
                )
                for i, order in enumerate(panels)
            ]
            history.append(np.mean(traces, axis=0))
    return {key: np.stack(traces) for key, traces in runs.items()}


def study(p):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    _, _, y = next(pool for pool in pools if pool[0] == "expanded_37")
    bank = p.bank("study")
    hist = gpu(p.training_grades("study")).float()
    mass = np.bincount(p.dom[bank]) / len(bank)
    rows = []
    for budget, plan in PLANS.items():
        models = [fit(hist, p.dom[bank], plan[0][1] // 5, s) for s in SEEDS]
        runs = simulate(p, y, mass, budget, models)
        for split in ("confirmation", "coverage"):
            q = p.study[split]
            truth = y[:, q]
            best = truth.mean(1).argmax()
            hits = np.stack([r[:, -1] @ truth for r in runs.values()])
            _, draws = bootstrap(hits, p.dom[q], p.group[q])
            for i, (method, traces) in enumerate(runs.items()):
                survival = traces[:, :, best].mean(0)
                for j in [0, 1] if method == "neural" else [0]:
                    lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
                    rows.append(
                        {
                            "budget": budget,
                            "split": split,
                            "method": method,
                            "ref": list(runs)[j],
                            "micro": hits[i].mean(),
                            "gain": (hits[i] - hits[j]).mean(),
                            "low": lo,
                            "high": hi,
                            "first": survival[0],
                            "second": survival[1],
                            "selected": survival[2],
                        }
                    )
    pd.DataFrame(rows).to_csv(
        REPORT / "screening.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    setup("cuda")
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        study(Protocol())
