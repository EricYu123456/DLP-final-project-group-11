"""Learn item discrimination from text and update it with sparse reference grades."""

from collections import defaultdict

import numpy as np
import torch
from select_probes import (
    ART,
    SEEDS,
    Protocol,
    discrimination,
    evaluate,
    gpu,
    setup,
    strict_cells,
)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F


def abilities(y, dom):
    """Domain-balanced ability, excluding the target item when fitting the text heads."""
    means = np.stack([y[:, dom == d].mean(1) for d in range(5)], axis=1)
    raw = means.mean(1, keepdims=True)
    loo = raw + (means[:, dom] - y) / (5 * (np.bincount(dom)[dom] - 1))

    def standardize(x):
        return (x - x.mean(0)) / x.std(0)

    return standardize(raw)[:, 0], standardize(loo)


def text_prior(x, y, theta, train, valid, test, seed, nonlinear):
    torch.manual_seed(seed)
    head = (
        nn.Sequential(nn.Linear(768, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 2))
        if nonlinear
        else nn.Linear(768, 2)
    ).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)

    def params(features):
        a, b = head(features).unbind(-1)
        return torch.stack((F.softplus(a), b), dim=-1)

    def loss(ix):
        a, b = params(x[ix]).unbind(-1)
        return F.binary_cross_entropy_with_logits(a * theta[:, ix] + b, y[:, ix])

    best = float("inf")
    for step in range(500):
        head.train()
        ix = train[torch.randint(len(train), (256,), device=x.device)]
        opt.zero_grad(set_to_none=True)
        loss(ix).backward()
        opt.step()
        if (step + 1) % 25 == 0:
            head.eval()
            with torch.no_grad():
                value = loss(valid).item()
                if value < best:
                    best = value
                    weights = {k: v.cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(weights)
    with torch.no_grad():
        return params(test).double()


def update(prior, theta, grades):
    """Penalized logistic fit of slope and intercept, independent across items."""
    design = torch.stack((theta, torch.ones_like(theta)), 1)
    coef = prior.clone()
    eye = torch.eye(2, dtype=prior.dtype, device=prior.device)
    for _ in range(10):
        prob = (coef @ design.T).sigmoid()
        grad = (prob - grades.T) @ design + (coef - prior)
        hess = design.T @ ((prob * (1 - prob))[:, :, None] * design) + eye
        coef -= torch.linalg.solve(hess, grad.unsqueeze(-1)).squeeze(-1)
        coef[:, 0].clamp_(min=0)
    return coef


def information(coef, ability):
    slope, intercept = coef.unbind(-1)
    prob = (slope * ability + intercept).sigmoid()
    return (slope.square() * prob * (1 - prob)).cpu().numpy()


def selectors(p, bank, ids):
    y = p.training_grades("study").astype(float)
    dom = p.dom[bank]
    train, valid = train_test_split(
        np.arange(len(bank)), test_size=0.15, stratify=dom, random_state=771
    )
    p.check(bank[train], bank[valid])
    theta, train_loo = abilities(y[:, train], dom[train])
    loo = np.empty_like(y)
    loo[:, train] = train_loo
    loo[:, valid] = theta[:, None]
    point = float(np.quantile(theta, 0.8))
    grades = strict_cells(p.models["train"], p.ids[ids]).astype(float)
    base = gpu(np.tile([0.7, 0.0], (len(ids), 1)))
    scores = defaultdict(list)
    scores["all_62"].append(information(update(base, gpu(theta), gpu(grades)), point))
    scores["historical"].append(
        discrimination(grades, np.broadcast_to(y.mean(1, keepdims=True), grades.shape))
    )
    x, test = gpu(p.x[bank]), gpu(p.x[ids])
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        ref = np.array(
            [rng.choice(group) for group in np.array_split(theta.argsort(), 8)]
        )
        a, obs = gpu(theta[ref]), gpu(grades[ref])
        scores["reference_8"].append(information(update(base, a, obs), point))
        scores["correlation_8"].append(
            discrimination(
                grades[ref], np.broadcast_to(theta[ref, None], grades[ref].shape)
            )
        )
        for name in ("linear", "neural"):
            prior = text_prior(
                x,
                gpu(y).float(),
                gpu(loo).float(),
                gpu(train),
                gpu(valid),
                test,
                seed,
                name == "neural",
            )
            scores[name].append(information(prior, point))
            scores[name + "_8"].append(information(update(prior, a, obs), point))
    np.savez_compressed(ART / "sparse_scores.npz", ids=ids, **scores)
    return scores


if __name__ == "__main__":
    setup("cuda")
    ART.mkdir(exist_ok=True)
    p = Protocol()
    bank, ids = p.bank("study"), np.unique(p.study["panels"])
    p.check(bank, ids, p.study["confirmation"])
    p.check(ids, p.study["confirmation"])
    with threadpool_limits(limits=2):
        scores = selectors(p, bank, ids)
        compare = {
            "neural": ("random", "linear"),
            "neural_8": (
                "random",
                "neural",
                "linear_8",
                "reference_8",
                "correlation_8",
                "historical",
            ),
            "all_62": ("random", "historical"),
        }
        evaluate(
            p, ids, scores, {"equal": np.full(5, 0.2)}, compare, "sparse_history.csv"
        )
