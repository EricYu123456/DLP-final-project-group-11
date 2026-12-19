"""Query-to-probe attention with a matched domain-only ablation."""

from itertools import product

import numpy as np
import pandas as pd
import torch
from switch_study import (
    ART,
    BUDGETS,
    CORE,
    REPORT,
    ROOT,
    SEEDS,
    Protocol,
    bootstrap,
    encoders,
    gpu,
    input_context,
    pool_outcomes,
    prefix,
    setup,
    strict_cells,
    test_rosters,
)
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.probe_attention import (
    ProbeAttention,
    domain_average,
    fixed_weights,
    relative_loss,
    residual_scores,
)

PENALTIES = (float("inf"), 160.0, 40.0, 10.0, 0.0)
TEMPERATURES = (2.0, 8.0, 16.0)


def fit(p, seed):
    path = ART / f"attention_{seed}.pt"
    torch.manual_seed(seed)
    net = ProbeAttention().cuda()
    if path.exists():
        net.load_state_dict(torch.load(path, weights_only=True))
        return net.eval()
    rng = np.random.default_rng(seed)
    bank = p.bank("study")
    x, y = gpu(p.x[bank]), gpu(p.training_grades("study")).float()
    strata = [np.flatnonzero(p.dom[bank] == i) for i in range(5)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for step in range(1200):
        # Every episode holds out all of its probes from the query draw.
        count = rng.choice([4, 12, 16])
        support = np.concatenate([rng.choice(s, count, replace=False) for s in strata])
        eligible = np.ones(len(bank), bool)
        eligible[support] = False
        query = rng.choice(np.flatnonzero(eligible), 128, replace=False)
        s, q = gpu(support), gpu(query)
        loss = relative_loss(net(x[s], x[q]), y[:, s], y[:, q])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.save(net.state_dict(), path)
    print("fit", seed, "final batch loss", loss.item(), flush=True)
    return net.eval()


def kernels(net, x, panel, q, dom):
    w = net(x[panel], x[q])
    yield "attention", 8.0, w
    yield "domain", 8.0, domain_average(w, dom)
    similarity = x[q] @ x[panel].T
    for t in TEMPERATURES:
        yield "cosine", t, (t * similarity).softmax(-1)


@torch.no_grad()
def calibrate(p, nets, mass):
    """Select one penalty per method, pooling budgets, networks and validation panels."""
    dev, ids = p.development("study"), p.models["val"]
    truth = gpu(strict_cells(ids, p.ids[dev])).double()
    x = gpu(p.x)
    totals = {}
    for panel_seed in SEEDS:
        support = p.support("study", panel_seed)
        p.check(support, dev, p.study["active"], p.study["confirmation"])
        obs = gpu(strict_cells(ids, p.ids[support])).double()
        for k, net in product(BUDGETS, nets.values()):
            panel = support[:k]
            dom = gpu(p.dom[panel])
            prior = fixed_weights(dom, mass)
            for name, t, w in kernels(net, x, panel, dev, dom):
                w = w.double()
                for penalty in PENALTIES:
                    score = residual_scores(obs[:, :k], prior, w, penalty)
                    hit = truth.gather(0, score.argmax(0, keepdim=True))
                    key = name, t, penalty
                    totals[key] = totals.get(key, 0) + hit.mean()
    rows = [
        {"method": m, "scale": t, "penalty": b, "dev_micro": float(v) / 27}
        for (m, t, b), v in totals.items()
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(REPORT / "attention_development.csv", index=False)
    best = frame.loc[frame.groupby("method").dev_micro.idxmax()]
    print(best.to_string(index=False), flush=True)
    return {r.method: (r.scale, r.penalty) for r in best.itertuples()}


def summarize(
    cond,
    runs,
    truth,
    dom,
    groups,
    rows,
    target="attention",
    comparisons=("matched_domain", "domain", "cosine", CORE),
):
    methods = list(runs[0])
    choice = np.array([[r[m] for r in runs] for m in methods])
    hits = truth[choice, np.arange(len(dom))].astype(float)
    panels = hits.reshape(len(methods), 15, len(SEEDS), -1).mean(2)
    macro_boot, boot = bootstrap(panels, dom, groups)
    for i, method in enumerate(methods):
        outcomes = pool_outcomes(choice[i], truth, dom)
        refs = ["fixed"]
        if method == target:
            refs.extend(comparisons)
        for ref in refs:
            j = methods.index(ref)
            diff = hits[i] - hits[j]
            lo, hi = np.quantile(boot[i] - boot[j], [0.025, 0.975])
            ml, mh = np.quantile(macro_boot[i] - macro_boot[j], [0.025, 0.975])
            rows.append(
                dict(
                    **cond,
                    method=method,
                    reference=ref,
                    micro=hits[i].mean(),
                    macro=np.mean(
                        [hits[i][:, dom == d].mean() for d in np.unique(dom)]
                    ),
                    gain=diff.mean(),
                    macro_gain=np.mean(
                        [diff[:, dom == d].mean() for d in np.unique(dom)]
                    ),
                    macro_low=ml,
                    macro_high=mh,
                    change_rate=(choice[i] != choice[j]).mean(),
                    low=lo,
                    high=hi,
                    wins=(panels[i].mean(1) > panels[j].mean(1)).sum(),
                    rescues=(diff > 0).sum(1).mean(),
                    harms=(diff < 0).sum(1).mean(),
                    shuffle_gain=(hits[i] - outcomes["shuffled"]).mean(),
                )
            )


@torch.no_grad()
def evaluate(p, nets, selected, mass):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    rosters = {name: labels[ids.argsort()] for name, ids, labels in pools}
    conf, active = p.study["confirmation"], p.study["active"]
    q = np.r_[conf, active]
    p.check(conf, active)
    p.check(p.development("study"), q)
    stages = {"confirmation": slice(0, len(conf)), "active": slice(len(conf), None)}
    x, frozen = gpu(p.x), encoders(p, q, False)
    rows, diagnostics = [], []
    for k in BUDGETS:
        results = {name: [] for name in rosters}
        for panel_seed, support in zip(p.study["seeds"], p.study["panels"]):
            panel = prefix(p, support, k)
            p.check(panel, q)
            dom = gpu(p.dom[panel])
            prior = fixed_weights(dom, mass)
            obs = {name: gpu(y[:, panel]).double() for name, y in rosters.items()}
            for seed, net in nets.items():
                weights = {
                    name: w.double()
                    for name, t, w in kernels(net, x, panel, q, dom)
                    if selected[name][0] == t
                }
                mpnet, beta, features, query = frozen[seed][0][CORE]
                for stage, ix in stages.items():
                    diagnostics.append(
                        {
                            "split": stage,
                            "k": k,
                            "seed": seed,
                            "panel": panel_seed,
                            "effective_probes": (
                                1 / weights["attention"][ix].square().sum(1)
                            )
                            .mean()
                            .item(),
                        }
                    )
                for name, y in obs.items():
                    scores = {
                        m: residual_scores(y, prior, w, selected[m][1])
                        for m, w in weights.items()
                    }
                    # Preserve both the learned domain mass and the original shrinkage.
                    strength = 1 / (
                        1
                        + selected["attention"][1]
                        * weights["attention"].square().sum(1)
                    )
                    base = (y @ prior)[:, None]
                    scores["matched_domain"] = base + strength * (
                        y @ weights["domain"].T - base
                    )
                    scores["fixed"] = base.expand(-1, len(q))
                    scores["raw_attention"] = y @ weights["attention"].T
                    mean, std = mpnet.scores(
                        mpnet.encode(features[panel], dom, y.float()), query
                    )
                    scores[CORE] = mean - beta * std
                    results[name].append(
                        {m: s.argmax(0).cpu().numpy() for m, s in scores.items()}
                    )
        for name, runs in results.items():
            for stage, ix in stages.items():
                subset = [{m: c[ix] for m, c in r.items()} for r in runs]
                truth = rosters[name][:, q[ix]]
                assert np.isfinite(truth).all()
                summarize(
                    {"dataset": name, "split": stage, "k": k},
                    subset,
                    truth,
                    p.dom[q[ix]],
                    p.group[q[ix]],
                    rows,
                )
        print("evaluated", k, flush=True)
    pd.DataFrame(rows).to_csv(
        REPORT / "attention.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(diagnostics).groupby(["split", "k"]).effective_probes.mean().to_csv(
        REPORT / "effective_probes.csv"
    )


if __name__ == "__main__":
    setup("cuda")
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    p = Protocol()
    with threadpool_limits(limits=2):
        bank = p.bank("study")
        p.check(bank, p.development("study"))
        mass = gpu(np.bincount(p.dom[bank]) / len(bank))
        nets = {s: fit(p, s) for s in SEEDS}
        selected = calibrate(p, nets, mass)
        evaluate(p, nets, selected, mass)
