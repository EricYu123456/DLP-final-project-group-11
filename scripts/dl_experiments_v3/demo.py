"""Route raw English prompts on CPU. No calls to candidate LLMs."""

import argparse
import json

import numpy as np
import torch
from replay_cpu import ROOT, STUDY_PLANS, allocate, decisions, load_data, trial_orders
from threadpoolctl import threadpool_limits

# isort: split
from coldstart.dl_router.domain_reliability import train_domain_net


def encode(prompts):
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        "sentence-transformers/all-mpnet-base-v2", device="cpu"
    )
    return encoder.encode(prompts, show_progress_bar=False)


def probabilities(embeddings, bank, dom, query):
    x = torch.from_numpy(embeddings[bank])
    d = torch.from_numpy(dom[bank])
    preds = []
    for seed in (11, 23, 37):
        net = train_domain_net(x, d, seed)
        with torch.inference_mode():
            preds.append(net(torch.from_numpy(query)).softmax(1))
    return torch.stack(preds).mean(0).numpy()


def onboard(study, grades, dom, mass, gate=False):
    ids = study["models"]["expanded_37"]
    plan = STUDY_PLANS[len(ids)]
    seed, panel = study["seeds"][0], study["panels"][0]
    blocks = [np.flatnonzero(dom[panel] == d) for d in range(len(mass))]
    orders, ties = trial_orders(blocks, seed, 60 * len(ids), len(ids))
    quota = allocate(mass, plan, "proportional")
    y = grades[np.ix_(ids, panel)]
    live, routes = decisions(y, orders[0], mass, plan, quota, ties[0, :1])
    winner = int(routes["single"][0, 0])
    direct = routes["direct"][0]
    if gate:
        from challenge import contrasts, train

        features, _ = contrasts(y, orders[0], quota[-1], mass, routes, live.shape[1])
        gains = train()(features)[0][0]
    records = []
    for d, candidate in enumerate(direct):
        items = orders[0][d][: quota[-1, d]]
        a, b = y[winner, items], y[candidate, items]
        records.append(
            {
                "items": len(items),
                "wins": int((b > a).sum()),
                "losses": int((a > b).sum()),
            }
        )
        if gate:
            records[-1]["predicted_gain_pp"] = (
                round(float(100 * gains[d]), 3) if candidate != winner else 0.0
            )
            records[-1]["accept"] = bool(candidate != winner and gains[d] > 0)
    return live[0], winner, direct, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stem",
        action="store_true",
        help="Route question-only text with neural tie resolution and probability overrides",
    )
    parser.add_argument(
        "--mixed", action="store_true", help="Use the raw and question-only ensemble"
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Train the optional switch network on historical models",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--prompt", nargs="+", help="One or more quoted English questions"
    )
    group.add_argument(
        "--prompt-id", type=int, nargs="+", help="EmbedLLM confirmation IDs"
    )
    args = parser.parse_args()
    if args.stem:
        from stem_demo import WEIGHTS as STEM_WEIGHTS
        from stem_demo import route_text

        if args.mixed or args.gate:
            parser.error(
                "--stem already includes a mixed classifier and uses its own selection rule."
            )
        if not STEM_WEIGHTS.exists():
            parser.error("Run python scripts/dl_experiments_v3/stem_demo.py first.")
        print(
            json.dumps(
                route_text(args.prompt, args.prompt_id), indent=2, ensure_ascii=False
            )
        )
        return
    study, grades, dom, mass = load_data()
    ids = study["models"]["expanded_37"]
    live, single, direct, records = onboard(study, grades, dom, mass, args.gate)
    data = ROOT / "data/processed"
    meta = json.loads((data / "embedllm.json").read_text(encoding="utf-8"))
    names = [meta["model_names"][i] for i in ids]
    with np.load(data / "embedllm.npz") as f:
        embeddings = f["embeddings"]
        domains = [
            meta["benchmark_names"][i]
            for i in np.unique(f["benchmark_ids"][study["bank"]])
        ]
    if args.prompt_id and not set(args.prompt_id).issubset(study["queries"]):
        parser.error(f"Use confirmation IDs such as {study['queries'][:3]}")
    if args.mixed:
        from mixed_text import DEMO_WEIGHTS, WEIGHTS, load_mixed, normalize, predict

        weights = DEMO_WEIGHTS if DEMO_WEIGHTS.exists() else WEIGHTS
        if not weights.exists():
            parser.error(
                "Run python scripts/dl_experiments_v3/mixed_text.py --fit-only first."
            )
        query = (
            encode([normalize(t, True) for t in args.prompt])
            if args.prompt
            else embeddings[args.prompt_id]
        )
        probs = predict(load_mixed(weights), query)
    else:
        query = encode(args.prompt) if args.prompt else embeddings[args.prompt_id]
        probs = probabilities(embeddings, study["bank"], dom, query)
    plan = STUDY_PLANS[len(ids)]
    output = {
        "classifier": "mixed" if args.mixed else "original",
        "panel_seed": study["seeds"][0],
        "stages": [
            {"candidates": n, "extra_items": k, "grades": n * k} for n, k in plan
        ],
        "total_grades": sum(n * k for n, k in plan),
        "finalists": [names[i] for i in live],
        "overall_winner": names[single],
        "queries": [],
    }
    for q, p in zip(args.prompt or args.prompt_id, probs):
        d = p.argmax()
        output["queries"].append(
            {
                "input": q,
                "domain": domains[d],
                "probabilities": dict(zip(domains, p.astype(float).round(5).tolist())),
                "selected": names[direct[d]],
                "vs_overall_winner": records[d],
            }
        )
        if args.gate:
            output["queries"][-1]["gated_selection"] = names[
                direct[d] if records[d]["accept"] else single
            ]
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
