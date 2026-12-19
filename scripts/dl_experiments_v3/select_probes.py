"""Can a text-only selector find probes that separate strong models?"""

import numpy as np
import pandas as pd
import torch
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
    strict_cells,
    test_rosters,
)
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F


def discrimination(y, strength):
    """Signed correlation with ability among the stronger half, per question."""
    top = np.argsort(-strength, axis=0, kind="stable")[: len(y) // 2]
    a = np.take_along_axis(strength, top, axis=0)
    b = np.take_along_axis(y, top, axis=0)
    a, b = a - a.mean(0), b - b.mean(0)
    denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return (a * b).sum(0) / denom.clip(1e-12)


def train(p, bank, candidates):
    y = p.training_grades("study").astype(float)
    # Every training item's own grade is excluded from the ability ranking.
    target = discrimination(y, (y.sum(1, keepdims=True) - y) / (len(bank) - 1))
    x = gpu(p.x[bank])
    t = gpu(target).float()
    strata = [np.flatnonzero(p.dom[bank] == d) for d in range(5)]
    prob = np.sqrt([len(s) for s in strata])
    prob /= prob.sum()
    estimates = {"linear": [], "neural": []}
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        learners = {
            "linear": nn.Linear(768, 1, bias=False).cuda(),
            "neural": nn.Sequential(
                nn.Linear(768, 64),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1, bias=False),
            ).cuda(),
        }
        opt = torch.optim.AdamW(
            [v for net in learners.values() for v in net.parameters()], lr=0.002
        )
        for _ in range(600):
            d = rng.choice(5, p=prob)
            i, j = gpu(rng.choice(strata[d], size=(2, 256)))
            direction = (t[i] - t[j]).sign()
            opt.zero_grad(set_to_none=True)
            for net in learners.values():
                diff = net(x[i]).flatten() - net(x[j]).flatten()
                loss = F.softplus(-direction * diff).mean()
                loss.backward()
            opt.step()
        with torch.no_grad():
            for name, net in learners.items():
                estimates[name].append(
                    net.eval()(gpu(p.x[candidates])).flatten().cpu().numpy()
                )
                torch.save(net.state_dict(), ART / f"probe_{name}_{seed}.pt")
    # Separate information-rich diagnostic, never an input to the text models.
    hist = strict_cells(p.models["train"], p.ids[candidates])
    observed = discrimination(
        hist, np.broadcast_to(y.mean(1, keepdims=True), hist.shape)
    )
    estimates["historical"] = [observed]
    return estimates


def diverse(x):
    cosine = x @ x.T
    chosen = [cosine.mean(1).argmin()]
    for _ in range(11):
        closest = cosine[:, chosen].max(1)
        closest[chosen] = np.inf
        chosen.append(closest.argmin())
    return chosen


def orders(p, pool, seed, ids, scores):
    """One ordered list per domain. Prefixes are nested across budgets."""
    blocks = np.stack([pool[p.dom[pool] == d] for d in range(5)])
    assert blocks.shape == (5, 40)
    rng = np.random.default_rng(seed)
    yield "prefix", [blocks]
    yield (
        "random",
        [np.stack([rng.permutation(row) for row in blocks]) for _ in range(16)],
    )
    yield "diverse", [np.stack([row[diverse(p.x[row])] for row in blocks])]
    for name, estimates in scores.items():
        ordered = []
        for pred in estimates:
            values = pred[np.searchsorted(ids, blocks)]
            ordered.append(
                np.take_along_axis(blocks, np.argsort(-values, kind="stable"), axis=1)
            )
        yield name, ordered


def expected_hit(grades, truth, weights):
    """Integrate uniform tie-breaking exactly, without consulting query labels for selection."""
    by_domain = grades.mean(-1, dtype=float)
    value = by_domain @ weights
    tied = np.isclose(value, value.max(), rtol=0, atol=1e-12)
    return truth[tied].mean(0, dtype=float)


def study(p):
    bank, q = p.bank("study"), p.study["confirmation"]
    ids = np.unique(p.study["panels"])
    p.check(bank, q, ids)
    p.check(ids, q)
    scores = train(p, bank, ids)
    weighting = {
        "equal": np.full(5, 0.2),
        "fixed": np.bincount(p.dom[bank]) / len(bank),
    }
    compare = {"neural": ("random", "linear", "diverse", "prefix")}
    evaluate(p, ids, scores, weighting, compare, "probe_selection.csv")


def evaluate(p, ids, scores, weighting, compare, filename):
    q = p.study["confirmation"]
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    batches = [
        dict(orders(p, panel, seed, ids, scores))
        for panel, seed in zip(p.study["panels"], p.study["seeds"])
    ]
    rows = []
    for dataset, _, y in pools:
        truth = y[:, q]
        assert np.isfinite(truth).all()
        for k in (20, 60):
            for rule, weights in weighting.items():
                methods = list(batches[0])
                hits = np.stack(
                    [
                        np.stack(
                            [
                                np.mean(
                                    [
                                        expected_hit(
                                            y[:, order[:, : k // 5]], truth, weights
                                        )
                                        for order in batch[m]
                                    ],
                                    axis=0,
                                )
                                for batch in batches
                            ]
                        )
                        for m in methods
                    ]
                )
                _, boot = bootstrap(hits, p.dom[q], p.group[q])
                means = hits.mean(2)
                for i, name in enumerate(methods):
                    for ref in compare.get(name, ("random",)):
                        j = methods.index(ref)
                        lo, hi = np.quantile(boot[i] - boot[j], [0.025, 0.975])
                        rows.append(
                            {
                                "dataset": dataset,
                                "k": k,
                                "rule": rule,
                                "selector": name,
                                "reference": ref,
                                "micro": means[i].mean(),
                                "panel_sd": means[i].std(ddof=1),
                                "regret": truth.mean(1, dtype=float).max()
                                - means[i].mean(),
                                "gain": (means[i] - means[j]).mean(),
                                "low": lo,
                                "high": hi,
                                "wins": (means[i] > means[j]).sum(),
                            }
                        )
    pd.DataFrame(rows).to_csv(REPORT / filename, index=False, float_format="%.8f")


if __name__ == "__main__":
    setup("cuda")
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        study(Protocol())
