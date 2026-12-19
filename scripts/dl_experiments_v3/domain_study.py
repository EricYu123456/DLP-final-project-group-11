"""Measure how much of each candidate's domain advantage survives sampling noise."""

import numpy as np
import pandas as pd
import torch
from attention_study import fixed_weights, residual_scores, summarize
from switch_study import (
    ART,
    BUDGETS,
    REPORT,
    ROOT,
    SEEDS,
    Protocol,
    gpu,
    input_context,
    prefix,
    setup,
    test_rosters,
)
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.domain_reliability import domain_profiles, train_domain_net


def fit_domains(p, seed):
    bank = p.bank("study")
    net = train_domain_net(gpu(p.x[bank]), gpu(p.dom[bank]), seed)
    torch.save(net.state_dict(), ART / f"domain_{seed}.pt")
    return net.eval()


def routes(y, dom, mass, probs, cosine):
    base, delta, rel, shared = domain_profiles(y, dom, mass)
    equal = torch.full_like(mass, 1 / len(mass))
    flat, offset, balanced, _ = domain_profiles(y, dom, equal)
    scores = {
        "fixed": base.expand(-1, len(probs)),
        "equal": flat.expand(-1, len(probs)),
        "unshrunk": base + delta @ probs.T,
        "reliable": base + (delta * rel) @ probs.T,
        "shared": base + shared * (delta @ probs.T),
        "reliable_equal": flat + (offset * balanced) @ probs.T,
        "cosine": residual_scores(y, fixed_weights(dom, mass), cosine, 10.0),
    }
    return {name: z.argmax(0).cpu().numpy() for name, z in scores.items()}, rel, shared


@torch.no_grad()
def evaluate(p, nets):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    _, pools = test_rosters(d, split, prepared, family)
    rosters = {name: y[ids.argsort()] for name, ids, y in pools}
    conf, coverage = p.study["confirmation"], p.study["coverage"]
    q = np.r_[conf, coverage]
    p.check(conf, coverage)
    p.check(p.development("study"), q)
    stages = {"confirmation": slice(0, len(conf)), "coverage": slice(len(conf), None)}
    x = gpu(p.x)
    mass = gpu(np.bincount(p.dom[p.bank("study")])).double()
    mass /= mass.sum()
    predictions = [net(x[q]).softmax(-1).double() for net in nets]
    for stage, ix in stages.items():
        accuracy = np.mean(
            [
                (prob[ix].argmax(1).cpu().numpy() == p.dom[q[ix]]).mean()
                for prob in predictions
            ]
        )
        print(stage, "domain accuracy", accuracy, flush=True)
    rows, diagnostics = [], []
    for k in BUDGETS:
        runs = {name: [] for name in rosters}
        for panel_seed, support in zip(p.study["seeds"], p.study["panels"]):
            panel = prefix(p, support, k)
            p.check(panel, q)
            dom = gpu(p.dom[panel])
            cosine = (2 * (x[q] @ x[panel].T)).softmax(-1).double()
            for name, labels in rosters.items():
                y = gpu(labels[:, panel]).double()
                for probs in predictions:
                    r, rel, shared = routes(y, dom, mass, probs, cosine)
                    runs[name].append(r)
                diagnostics.append(
                    dict(
                        dataset=name,
                        k=k,
                        panel=panel_seed,
                        shared=shared.item(),
                        **{f"domain_{i}": v for i, v in enumerate(rel.tolist())},
                    )
                )
        for name, records in runs.items():
            for stage, ix in stages.items():
                subset = [{m: c[ix] for m, c in r.items()} for r in records]
                truth = rosters[name][:, q[ix]]
                assert np.isfinite(truth).all()
                summarize(
                    {"dataset": name, "split": stage, "k": k},
                    subset,
                    truth,
                    p.dom[q[ix]],
                    p.group[q[ix]],
                    rows,
                    "reliable",
                    ("unshrunk", "shared", "equal", "reliable_equal", "cosine"),
                )
    pd.DataFrame(rows).to_csv(REPORT / "domain.csv", index=False, float_format="%.8f")
    pd.DataFrame(diagnostics).to_csv(
        REPORT / "reliability.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    setup("cuda")
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    protocol = Protocol()
    with threadpool_limits(limits=2):
        evaluate(protocol, [fit_domains(protocol, s) for s in SEEDS])
