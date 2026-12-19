"""Meta-train the text projection to resolve probe ties on historical models."""

import numpy as np
import pandas as pd
import torch
from local_fit import SEEDS, text_features
from threadpoolctl import threadpool_limits
from torch import nn
from transfer_tie import (
    REPORT,
    SPLITS,
    STUDY_PLANS,
    allocate,
    bootstrap,
    records,
    run_plan,
    setup,
    stems,
)


def episodes(grades, labels, n, steps=500, batch=12):
    rng = np.random.default_rng(3301)
    a, b = np.triu_indices(16, k=1)
    for step in range(steps):
        d = step % len(n)
        domain = np.flatnonzero(labels == d)
        k = min(n[d], len(domain) // 2)
        ids = np.stack([rng.choice(domain, k + 8, replace=False) for _ in range(batch)])
        obs = grades[:, ids[:, :k]].transpose(1, 0, 2)
        count = obs.sum(2)
        top = np.lexsort((rng.random(count.shape), -count), axis=1)[:, :16]
        trial = np.arange(batch)
        support = obs[trial[:, None], top]
        diff = support[:, a] - support[:, b]
        valid = (diff.sum(2) == 0) & (diff != 0).any(2)
        pick = np.where(valid, rng.random(valid.shape), np.inf).argmin(1)
        left = top[trial, a[pick]]
        right = top[trial, b[pick]]
        delta = grades[left[:, None], ids] - grades[right[:, None], ids]
        ok = valid.any(1) & (delta[:, k:] != 0).any(1)
        if ok.any():
            yield torch.tensor(ids[ok]), torch.tensor(delta[ok]), k


def train(x, bank_size, batches, seed, linear):
    torch.manual_seed(seed)
    net = (
        nn.Linear(768, 4)
        if linear
        else nn.Sequential(
            nn.Linear(768, 96), nn.GELU(), nn.Dropout(0.2), nn.Linear(96, 4)
        )
    )
    log_scale = nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.AdamW([*net.parameters(), log_scale], lr=0.002)
    x = torch.tensor(x, dtype=torch.float32)
    for ids, delta, k in batches:
        z = net(x[ids])
        z = z - z[:, :k].mean(1, keepdim=True)
        probe = z[:, :k]
        ridge = 10 * probe.square().sum((1, 2)).clamp_min(1e-12) / k
        # Primal form of the same ridge solution used at inference.
        pt = probe.transpose(1, 2)
        beta = torch.linalg.solve(
            pt @ probe + ridge[:, None, None] * torch.eye(4), pt @ delta[:, :k, None]
        )
        margin = (z[:, k:] @ beta).squeeze(-1) * delta[:, k:]
        loss = nn.functional.softplus(
            -log_scale.exp() * margin[delta[:, k:] != 0]
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return net.eval()(x[bank_size:]).numpy()


def main():
    study, grades, dom, probes, features, pred, ids, split = records()
    bank = study["bank"]
    n = len(bank)
    mass = np.bincount(dom[bank]) / n
    plan = STUDY_PLANS[37]
    quota = allocate(mass, plan, "proportional")[-1]
    _, x = text_features(study)
    x = np.vstack([x, stems(ids[split != "confirmation"], "other_stems.npz")])
    y = grades[np.ix_(study["training_models"], bank)].astype(np.float32)
    batches = list(episodes(y, dom[bank], quota))
    print("Training pairs", sum(len(b[0]) for b in batches), flush=True)
    methods = {"pca_net": features["neural"]}
    for name in ("pair_linear", "pair_net"):
        methods[name] = [
            train(x, n, batches, seed, name == "pair_linear") for seed in SEEDS
        ]
    scores, moves, ties = run_plan(
        study, grades, dom, probes, methods, {"stem": pred["stem"]}, ids, plan
    )
    rows = []
    for s in SPLITS:
        use = split == s
        hits = scores[0][:, :, use]
        _, draws = bootstrap(hits, dom[ids[use]], np.arange(use.sum()))
        for i, method in enumerate(["random", "overall", *methods, "permuted"]):
            lo, hi = np.quantile(draws[4] - draws[i], [0.025, 0.975])
            row = dict(
                split=s,
                method=method,
                accuracy=hits[i].mean(),
                ties=ties[0, use].mean(),
                changed=moves[0, i, use].mean(),
                net_minus=(hits[4] - hits[i]).mean(),
                low=lo,
                high=hi,
            )
            for tag, mask in [
                ("correct", pred["stem"] == dom[ids]),
                ("wrong", pred["stem"] != dom[ids]),
            ]:
                row[tag + "_contribution"] = ((hits[i] - hits[0]) * mask[use]).mean()
            rows.append(row)
    df = pd.DataFrame(rows)
    print(df.pivot(index="method", columns="split", values="accuracy"))
    df.to_csv(REPORT / "pair_rank.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        main()
