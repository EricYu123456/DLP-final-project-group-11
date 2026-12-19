"""Distinguish benchmark formatting, text representations and routing decisions."""

import re

import numpy as np
import pandas as pd
import torch
from finalists import ART, REPORT, ROOT, SEEDS, bootstrap, outcomes, setup
from replay_cpu import load_data
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.domain_reliability import normalize, train_domain_net


def representations(texts, n, encoder, name):
    chars = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True
    )
    chars.fit(texts[:n])
    yield "chars", chars.transform(texts), chars
    if encoder is not None:
        vectors = encoder.encode(texts, batch_size=64, show_progress_bar=False)
        np.save(ART / f"text_{name}.npy", vectors)
        yield "mpnet", vectors, None


def heads(x, target, neural):
    n = len(target)
    linear = LinearSVC(
        class_weight="balanced", dual=True, random_state=11, max_iter=20000
    ).fit(x[:n], target)
    yield "linear", linear.predict
    if neural:
        nets = [
            train_domain_net(
                torch.tensor(x[:n], device="cuda"),
                torch.tensor(target, device="cuda"),
                seed,
            )
            for seed in SEEDS
        ]

        @torch.no_grad()
        def predict(q):
            query = torch.tensor(q, device="cuda")
            return (
                torch.stack([net(query).softmax(1) for net in nets])
                .mean(0)
                .argmax(1)
                .cpu()
                .numpy()
            )

        yield "neural", predict


def predictions(study, dom):
    bank, q = study["bank"], study["queries"]
    text = (
        pd.read_csv(ROOT / "data/raw/question_order.csv", index_col=0)
        .loc[bank + q, "prompt"]
        .tolist()
    )
    n = len(bank)
    encoder = SentenceTransformer(
        "sentence-transformers/all-mpnet-base-v2", device="cuda"
    )
    splits = {
        "raw": text,
        "clean": [normalize(t, True) for t in text],
        "stem": [normalize(t, False) for t in text],
    }
    for name in ("raw", "stem"):
        splits[name + "_shape"] = [re.sub(r"\w+", "x", t) for t in splits[name]]
    splits["prefix"] = [t[:40] for t in text]
    raw = {}
    pred = {"known": dom[q], "frozen": np.array(study["predictions"])}
    for name, texts in splits.items():
        assert all(texts), name
        enc = encoder if name in ("raw", "clean", "stem") else None
        for rep, x, vec in representations(texts, n, enc, name):
            for head, predict in heads(x, dom[bank], rep == "mpnet"):
                key = rep + "_" + head
                pred[name + "_" + key] = predict(x[n:])
                if name == "raw":
                    raw[key] = predict, vec
                elif enc is not None:
                    model, transform = raw[key]
                    pred["raw_to_" + name + "_" + key] = model(
                        transform.transform(texts[n:]) if transform else x[n:]
                    )
        print(name, "complete", flush=True)
    return pred


def measure(data, grades, dom, pred):
    labels = dom[data["queries"]]
    with np.load(ART / "routes_expanded_37.npz") as archive:
        routes = archive["staged"]
        assert np.array_equal(archive["ids"], data["models"]["expanded_37"])
        truth = grades[np.ix_(archive["ids"], data["queries"])]
    hits = np.stack([outcomes(routes, d, truth) for d in pred.values()])
    _, draws = bootstrap(hits, labels, np.arange(len(labels)))
    rows = []
    for i, (method, d) in enumerate(pred.items()):
        lo, hi = np.quantile(draws[i] - draws[0], [0.025, 0.975])
        # Uniform reassignment preserving exactly the same traffic per model in each trial.
        shares = np.bincount(d, minlength=5) / len(d)
        shuffled = (truth.mean(1, dtype=float)[routes] @ shares).mean()
        rows.append(
            {
                "method": method,
                "classification": (d == labels).mean(),
                "macro_f1": f1_score(labels, d, average="macro"),
                "accuracy": hits[i].mean(),
                "shuffled": shuffled,
                "vs_known": (hits[i] - hits[0]).mean(),
                "low": lo,
                "high": hi,
                **{f"recall_{j}": (d[labels == j] == j).mean() for j in range(5)},
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    setup("cuda")
    with threadpool_limits(limits=2):
        data, grades, dom, _ = load_data()
        result = measure(data, grades, dom, predictions(data, dom))
    result.to_csv(REPORT / "text_controls.csv", index=False, float_format="%.8f")
    print(result.iloc[:, :5].round(4).to_string(index=False))
