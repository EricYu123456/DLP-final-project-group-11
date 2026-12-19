"""Build CPU-only weights for routing new question stems."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from demo import encode
from mixed_text import ART, ROOT, fit, load_data, normalize
from replay_stem_cpu import REPORT, routes_by_panel
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.domain_reliability import domain_net
from coldstart.dl_router.stem_projection import project, projection, train_projections

WEIGHTS = ART / "stem_demo_cpu.pt"


def text_for(ids):
    return (
        pd.read_csv(ROOT / "data/raw/question_order.csv", index_col=0)
        .prompt.loc[ids]
        .tolist()
    )


def embed(text):
    return encode([normalize(t, False) or t.strip() for t in text])


def fit_demo():
    study, grades, dom, _ = load_data()
    bank = study["bank"]
    probes = np.unique(study["panels"])
    print("Encoding training and probe stems on CPU", flush=True)
    x = embed(text_for(np.r_[bank, probes]))
    n = len(bank)
    with np.load(ROOT / "data/processed/embedllm.npz") as f:
        raw = f["embeddings"][bank]
    with threadpool_limits(limits=2):
        heads = fit(np.vstack([raw, x[:n]]), np.tile(dom[bank], 2))
        nets, _ = train_projections(
            x[:n],
            grades[np.ix_(study["training_models"], bank)],
            dom[bank],
            (11, 23, 37),
        )
        z = project(nets, x[n:])
    ART.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            heads=[h.state_dict() for h in heads],
            nets=[net.state_dict() for net in nets],
            probes=torch.from_numpy(probes),
            features=torch.from_numpy(z),
        ),
        WEIGHTS,
    )
    print(WEIGHTS, flush=True)


@torch.no_grad()
def inputs(text):
    x = embed(text)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)

    def restore(factory, key):
        models = []
        for weights in state[key]:
            model = factory()
            model.load_state_dict(weights)
            models.append(model.eval())
        return models

    heads = restore(domain_net, "heads")
    nets = restore(projection, "nets")
    scores = torch.stack([h(torch.from_numpy(x)).softmax(1) for h in heads])
    prob = scores.mean(0).numpy().astype(float)
    prob /= prob.sum(1, keepdims=True)
    z = np.vstack([state["features"].numpy(), project(nets, x)])
    return state["probes"].numpy(), z, prob, scores.argmax(2).numpy()


def route_text(prompts, ids):
    study, grades, dom, _ = load_data()
    if ids and not set(ids).issubset(study["queries"]):
        raise ValueError("Use confirmation IDs, e.g. 448 3460.")
    text = text_for(ids) if ids else prompts
    probes, z, p, votes = inputs(text)
    models = np.array(study["models"]["expanded_37"])
    meta = json.loads(
        (ROOT / "data/processed/embedllm.json").read_text(encoding="utf-8")
    )
    names = np.array(meta["model_names"])[models]
    with np.load(ROOT / "data/processed/embedllm.npz") as f:
        domains = np.array(meta["benchmark_names"])[
            np.unique(f["benchmark_ids"][study["bank"]])
        ]
    chosen, switched, ties = [], [], []
    for r, s, t in routes_by_panel(study, grades, dom, probes, z, p):
        if not chosen:
            first_hard, first_net, first_single = r[0][0], r[1][0], s[0]
        chosen.append(r[3])
        switched.append(r[1] != r[3])
        ties.append(t)
    selected = np.concatenate(chosen)
    rate = np.concatenate(switched).mean(0)
    tie_rate = np.concatenate(ties).mean(0)
    out = []
    for j, question in enumerate(text):
        winner = selected[0, j]
        counts = np.bincount(selected[:, j], minlength=len(models))
        frequent = counts.argsort()[::-1]
        entry = dict(
            input=ids[j] if ids else question,
            domain=domains[p[j].argmax()],
            domain_probabilities=dict(zip(domains, p[j].round(6).tolist())),
            classifier_votes=domains[votes[:, j]].tolist(),
            first_trial=dict(
                selected=names[winner],
                model_id=int(models[winner]),
                overall=names[first_single],
                domain_winner=names[first_hard[j]],
                after_tie=names[first_net[j]],
                reason="override"
                if switched[0][0, j]
                else "tie"
                if ties[0][0, j]
                else "domain",
            ),
            tie_rate=tie_rate[j],
            override_rate=rate[j],
            selection_counts={names[i]: int(counts[i]) for i in frequent if counts[i]},
        )
        if ids:
            entry["historical_accuracy"] = float(
                grades[models[selected[:, j]], ids[j]].mean(dtype=float)
            )
        out.append(entry)
    return dict(
        classifier="cpu_mixed_stem",
        first_seed=study["seeds"][0],
        grades_per_trial=2220,
        panels=len(chosen),
        trials=len(selected),
        note="All inputs are assigned to one of five training sources. Selection counts measure stability, not correctness.",
        queries=out,
    )


def compare():
    study, grades, dom, _ = load_data()
    ids = study["queries"]
    probes, z, p, _ = inputs(text_for(ids))
    frozen = pd.read_csv(
        REPORT / "stem_queries.csv", index_col=0, float_precision="round_trip"
    ).loc[ids]
    ref = pd.read_csv(REPORT / "stem_probes.csv", index_col=0)
    assert np.array_equal(ref.index, probes)
    z0 = np.vstack([ref.to_numpy(), frozen.iloc[:, :4].to_numpy()]).astype(np.float32)
    p0 = frozen.iloc[:, 4:].to_numpy()
    models = study["models"]["expanded_37"]
    truth = grades[np.ix_(models, ids)]
    scores = []
    routes = [
        routes_by_panel(study, grades, dom, probes, u, v) for u, v in ((z, p), (z0, p0))
    ]
    for seed, ((a, _, _), (b, _, _)) in zip(study["seeds"], zip(*routes)):
        row = dict(
            seed=seed,
            agreement=(a[3] == b[3]).mean(),
            first_agreement=(a[3][0] == b[3][0]).mean(),
        )
        for method, r in (("cpu", a), ("frozen", b)):
            row[method] = truth[r[3], np.arange(len(ids))].mean(dtype=float)
        scores.append(row)
    df = pd.DataFrame(scores)
    df["domain_agreement"] = (p.argmax(1) == p0.argmax(1)).mean()
    df["mean_probability_error"] = np.abs(p - p0).mean()
    df.to_csv(REPORT / "cpu_stems.csv", index=False, float_format="%.8f")
    print(df.drop(columns="seed").mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare saved CPU weights against the frozen confirmation run",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        compare() if args.compare else fit_demo()
