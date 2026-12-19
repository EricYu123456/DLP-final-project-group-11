"""Train on paired raw and question-only inputs, evaluate on different renderings."""

import argparse

import numpy as np
import pandas as pd
import torch
from replay_cpu import ROOT, load_data, outcomes
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.domain_reliability import (
    domain_net,
    normalize,
    train_domain_net,
)

ART = ROOT / "artifacts/dl_extensions_v3"
WEIGHTS = ART / "mixed_domain.pt"
DEMO_WEIGHTS = ART / "mixed_domain_cpu.pt"


def fit(x, d, linear=False):
    return [
        train_domain_net(torch.from_numpy(x), torch.from_numpy(d), seed, linear)
        for seed in (11, 23, 37)
    ]


def load_mixed(path=WEIGHTS):
    states = torch.load(path, map_location="cpu", weights_only=True)
    nets = []
    for state in states:
        net = domain_net()
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets


@torch.no_grad()
def predict(nets, x):
    return (
        torch.stack([net(torch.from_numpy(x)).softmax(1) for net in nets])
        .mean(0)
        .numpy()
    )


def evaluate(study, grades, labels, models, inputs, with_options):
    from finalists import REPORT, bootstrap, setup

    setup("cuda")
    truth = grades[np.ix_(study["models"]["expanded_37"], study["queries"])]
    with np.load(ART / "routes_expanded_37.npz") as f:
        routes = f["staged"]
        single = outcomes(f["single"], labels, truth)
    rows = []
    for view, query in inputs.items():
        preds = {k: predict(net, query).argmax(1) for k, net in models.items()}
        hits = np.stack([single, *(outcomes(routes, p, truth) for p in preds.values())])
        for split, use in (
            ("all", np.ones(len(labels), bool)),
            ("options", with_options),
        ):
            if split == "options" and view != "clean":
                continue
            _, draws = bootstrap(hits[:, :, use], labels[use], np.flatnonzero(use))
            for i, (name, p) in enumerate(preds.items(), 1):
                row = {
                    "view": view,
                    "split": split,
                    "questions": use.sum(),
                    "model": name,
                    "classification": (p[use] == labels[use]).mean(),
                    "accuracy": hits[i][:, use].mean(),
                }
                for j, ref in enumerate(["single", *preds]):
                    lo, hi = np.quantile(draws[i] - draws[j], [0.025, 0.975])
                    row.update(
                        {
                            f"vs_{ref}": row["accuracy"] - hits[j][:, use].mean(),
                            f"low_{ref}": lo,
                            f"high_{ref}": hi,
                        }
                    )
                rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(REPORT / "mixed_text.csv", index=False, float_format="%.8f")
    print(result.iloc[:, :9].round(5).to_string(index=False))


def main(fit_only):
    study, grades, dom, _ = load_data()
    bank, queries = study["bank"], study["queries"]
    n = len(bank)
    text = pd.read_csv(ROOT / "data/raw/question_order.csv", index_col=0).prompt
    with np.load(ROOT / "data/processed/embedllm.npz") as f:
        x = f["embeddings"]
    raw = x[bank]
    if fit_only:
        from demo import encode

        stem = encode([normalize(t, False) for t in text.loc[bank]])
    else:
        stem = np.load(ART / "text_stem.npy")[:n]
    joint, target = np.vstack((raw, stem)), np.tile(dom[bank], 2)
    nets = fit(joint, target)
    ART.mkdir(parents=True, exist_ok=True)
    torch.save(
        [net.state_dict() for net in nets], DEMO_WEIGHTS if fit_only else WEIGHTS
    )
    if fit_only:
        return
    inputs = {
        "raw": x[queries],
        "clean": np.load(ART / "text_clean.npy")[n:],
        "stem": np.load(ART / "text_stem.npy")[n:],
    }
    options = np.array(
        [normalize(t, True) != normalize(t, False) for t in text.loc[queries]]
    )
    models = {
        "raw": fit(raw, dom[bank]),
        "linear": fit(joint, target, True),
        "mixed": load_mixed(),
    }
    evaluate(study, grades, dom[queries], models, inputs, options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="Build CPU demo weights directly from EmbedLLM",
    )
    with threadpool_limits(limits=2):
        main(parser.parse_args().fit_only)
