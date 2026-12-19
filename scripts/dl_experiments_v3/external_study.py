"""Frozen equal-cost comparison on LLMRouterBench and xRouteBench."""

import argparse

import numpy as np
import pandas as pd
import torch
from finalists import REPORT, allocate, decisions, outcomes, setup
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from transfer import compare

# isort: split
from confirm_external_panels import llmrouterbench, xroutebench

from coldstart.dl_router.domain_reliability import domain_net


def classifiers(seed, x, dom, query, return_logits=False):
    torch.manual_seed(seed)
    x, query = (torch.as_tensor(z, dtype=torch.float32) for z in (x, query))
    target = torch.as_tensor(dom, dtype=torch.long)
    n = int(target.max()) + 1
    predictions = {}
    for name, net in (("neural", domain_net(n)), ("linear", nn.Linear(x.shape[1], n))):
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for _ in range(200):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x), target)
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = net.eval()(query)
            predictions[name] = (logits if return_logits else logits.argmax(1)).numpy()
    return predictions


def sample_orders(dom, orders):
    counts = [np.bincount(dom[panel]) for panel in orders.values()]
    assert np.all(np.stack(counts) == counts[0])
    panels = {}
    for seed in range(10200, 10215):
        rng = np.random.default_rng(seed)
        panels[seed] = np.concatenate(
            [
                rng.choice(np.flatnonzero(dom == d), k, replace=False)
                for d, k in enumerate(counts[0])
            ]
        )
    print("Unique probes / support:", len(np.unique(list(panels.values()))), len(dom))
    return panels


def study(dataset, reader, rows, details, resample=False):
    models, tasks, x, _, dom, y, query, _, labels, truth, orders = reader()
    n = len(models)
    plan = ((n, 20), ((n + 2) // 3, 100), (2, 50))
    assert sum(m * k for m, k in plan) == 60 * n
    mass = np.bincount(dom) / len(dom)
    if resample:
        orders = sample_orders(dom, orders)
    hits = []
    for seed, panel in orders.items():
        assert len(np.unique(panel)) == len(panel) == 200
        blocks = [panel[dom[panel] == d] for d in range(len(tasks))]
        cap = np.array([len(b) for b in blocks])
        pred = classifiers(11 if resample else seed, x[panel], dom[panel], query)
        uniform = ((n, 60),)
        quotas = allocate(mass, plan, "proportional", cap)
        flat_quota = allocate(mass, uniform, "proportional", cap)
        rng = np.random.default_rng(seed)
        trials = []
        for _ in range(16 if resample else 1):
            order = [rng.permutation(b) for b in blocks] if resample else blocks
            tie = rng.random((32, 3, n))
            live, staged = decisions(y, order, mass, plan, quotas, tie)
            _, flat = decisions(y, order, mass, uniform, flat_quota, tie)
            trials.append((live, staged, flat))
        live = np.concatenate([t[0] for t in trials])
        staged, flat = [
            {k: np.concatenate([t[j][k] for t in trials]) for k in trials[0][j]}
            for j in (1, 2)
        ]
        choices = {
            "staged": (staged["direct"], pred["neural"]),
            "linear": (staged["direct"], pred["linear"]),
            "single": (staged["single"], pred["neural"]),
            "single_60": (flat["single"], pred["neural"]),
            "weighted_60": (flat["direct"], pred["neural"]),
            "known_domain": (staged["direct"], labels),
        }
        if resample:
            choices["reliable"] = (staged["reliable"], pred["neural"])
            # Diagnostics only, after all routes have been selected.
            rates = np.stack(
                [truth[:, labels == d].mean(1) for d in range(len(tasks))], axis=1
            )
            best = np.take_along_axis(live, rates[live].argmax(1), axis=1)
            choices["finalist_oracle"] = (best, labels)
            choices["pool_oracle"] = (rates.argmax(0)[None], labels)
            choices["fixed_oracle"] = (
                np.full((1, len(tasks)), truth.mean(1).argmax()),
                labels,
            )
        result = {
            name: outcomes(r[None], d, truth)[0] for name, (r, d) in choices.items()
        }
        hits.append(result)
        details.append(
            {
                "dataset": dataset,
                "seed": seed,
                "grades": n * 60,
                "neural_accuracy": (pred["neural"] == labels).mean(),
                "linear_accuracy": (pred["linear"] == labels).mean(),
                **{name: values.mean() for name, values in result.items()},
            }
        )
    compare(
        dataset,
        "external",
        {k: np.stack([r[k] for r in hits]) for k in hits[0]},
        labels,
        np.arange(len(labels)),
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resample", action="store_true")
    args = parser.parse_args()
    stem = "external_15" if args.resample else "external"
    setup("cuda")
    REPORT.mkdir(exist_ok=True)
    rows, details = [], []
    with threadpool_limits(limits=2):
        for dataset, reader in (
            ("LLMRouterBench", llmrouterbench),
            ("xRouteBench", xroutebench),
        ):
            study(dataset, reader, rows, details, args.resample)
            print(dataset, details[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPORT / f"{stem}.csv", index=False, float_format="%.8f")
    pd.DataFrame(details).to_csv(
        REPORT / f"{stem}_panels.csv", index=False, float_format="%.8f"
    )
