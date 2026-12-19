"""Does switching from the CPU router to MPNet help on unseen probe panels?"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dl_experiments_v2"))
from evaluate_v2 import (
    ALPHA,
    CORE,
    CPU,
    GATE,
    ROOT,
    SEEDS,
    STAND,
    Protocol,
    bootstrap,
    fit_pool,
    gate_inputs,
    gpu,
    input_context,
    load_encoder,
    load_gate,
    lora_features,
    panel_text,
    setup,
    test_rosters,
)

# isort: split
from panel_capabilities import template_membership
from panel_text_kernel import kernel
from run_routing import pool_outcomes

from coldstart.dl_router.data_bridge import strict_cells
from coldstart.dl_router.v2_gate import ALPHAS

ART = ROOT / "artifacts/dl_extensions_v3"
REPORT = ROOT / "reports/dl_extensions_v3"
BUDGETS = (20, 60, 200)


def prefix(p, support, k):
    # The study archive concatenates domains. Preserve the archived order at k=200.
    dom = p.dom[support]
    keep = np.concatenate([np.flatnonzero(dom == d)[: k // 5] for d in range(5)])
    assert len(keep) == k
    return support[np.sort(keep)]


def cpu_panel(p, texts, panel, q, seed, rosters):
    """Fit each roster separately. Only the question kernel is shared."""
    for i, (name, names, y) in enumerate(rosters):
        pool, _ = fit_pool(
            None,
            p.dom[panel],
            y,
            texts[panel],
            p.ids[panel],
            names,
            seed,
            text_only=True,
        )
        skill = pool["skill"]
        if i == 0:
            member = template_membership(texts[panel], texts[q], p.dom[panel])
            cross = kernel(skill["text_kernel"], texts[q], member)
        scores = skill["z"] @ member.T + skill["axes"] @ (cross @ skill["weights"]).T
        yield name, y, scores


@torch.no_grad()
def encoders(p, q, compare_v2):
    result = {}
    for seed in SEEDS:
        models = {}
        for variant in (CORE, STAND) if compare_v2 else (CORE,):
            net, cp = load_encoder("study", seed, variant)
            x = (
                gpu(p.x)
                if variant == CORE
                else lora_features("study", seed, "five_tasks", p.ids)
            )
            models[variant] = net, cp["beta"], x, net.questions(x[q])
        result[seed] = models, load_gate("study", seed) if compare_v2 else None
    return result


@torch.no_grad()
def scores(models, gate, p, panel, obs, cpu):
    """Keep labels for the query completely outside this function."""
    k = len(panel)
    d, y, base = gpu(p.dom[panel]), gpu(obs).float(), gpu(cpu).float()
    cpu_choice = cpu.argmax(0)
    routes = {CPU: cpu_choice}
    for name, (net, beta, x, query) in models.items():
        profile = net.encode(x[panel], d, y)
        mean, std = net.scores(profile, query)
        a, b, f = gate_inputs(base, mean, std, query, beta, k, True)
        routes[name] = (mean - beta * std).argmax(0).cpu().numpy()
        if name == CORE:
            # Budget, standardized top gaps, entropy, raw scales and MPNet flip risk.
            features = f[:, [0, 3, 4, 5, 6, 7, 8, 10]].cpu().numpy()
            routes["ability"] = np.full(len(cpu_choice), profile[0].argmax().item())
            blends = np.stack(
                [torch.lerp(a, b, w).argmax(0).cpu().numpy() for w in ALPHAS]
            )
            blends[0], blends[-1] = cpu_choice, routes[CORE]
        else:
            mlp, alpha = gate
            routes[GATE] = torch.lerp(a, b, mlp(f)).argmax(0).cpu().numpy()
            routes[ALPHA] = torch.lerp(a, b, alpha[k]).argmax(0).cpu().numpy()
    return routes, features, blends


def learn(p, texts, names):
    dev, ids = p.development("study"), p.models["val"]
    fit, tune = train_test_split(
        np.arange(len(dev)), test_size=1 / 3, random_state=771, stratify=p.dom[dev]
    )
    p.check(dev[fit], dev[tune], p.study["confirmation"], p.study["panels"].ravel())
    p.check(dev[tune], p.study["confirmation"], p.study["panels"].ravel())
    nets = encoders(p, dev, False)
    truth = strict_cells(ids, p.ids[dev])
    samples, calibration = [], {k: [] for k in BUDGETS}
    for seed in SEEDS:
        support = p.support("study", seed)
        p.check(support, dev, p.study["confirmation"])
        obs = strict_cells(ids, p.ids[support])
        for k in BUDGETS:
            panel = support[:k]
            roster = [("val", names.loc[ids].to_numpy(), obs[:, :k])]
            _, y, cpu = next(cpu_panel(p, texts, panel, dev, seed, roster))
            for models, gate in nets.values():
                r, f, blends = scores(models, gate, p, panel, y, cpu)
                diff = r[CPU] != r[CORE]
                hit = truth[blends, np.arange(len(dev))].astype(float)
                ix = fit[diff[fit]]
                samples.append((f[ix], hit[-1, ix] - hit[0, ix]))
                calibration[k].append((f[tune], hit[:, tune]))
    x, gain = map(np.concatenate, zip(*samples))
    estimators = {
        "linear": Ridge(alpha=10),
        "switch": MLPRegressor(
            hidden_layer_sizes=(16,), max_iter=100, batch_size=512, random_state=771
        ),
    }
    regressors = {
        n: make_pipeline(StandardScaler(), m).fit(x, gain)
        for n, m in estimators.items()
    }
    policy = {}
    for k, data in calibration.items():
        f = np.concatenate([row[0] for row in data])
        hit = np.concatenate([row[1] for row in data], axis=1)
        policy[k] = {
            "blend": int(hit.mean(1).argmax()),
            "pure": int(hit[-1].sum() > hit[0].sum()),
        }
        for name, pred in predictions(regressors, f).items():
            # Endpoints are always-MPNet and always-CPU. Prefer fewer switches on ties.
            grid = np.r_[np.inf, np.quantile(pred, np.arange(0.95, 0, -0.05)), -np.inf]
            values = [np.where(pred > t, hit[-1], hit[0]).sum() for t in grid]
            policy[k][name] = float(grid[np.argmax(values)])
    print(
        "development",
        len(fit),
        len(tune),
        "disagreements",
        len(gain),
        policy,
        flush=True,
    )
    return regressors, policy


def predictions(regressors, f):
    return {
        "gap": f[:, 4] - f[:, 1],
        **{name: model.predict(f) for name, model in regressors.items()},
    }


def decide(regressors, policy, routes, features, blends):
    routes["pure"] = blends[-policy["pure"]]
    routes["blend"] = blends[policy["blend"]]
    for name, pred in predictions(regressors, features).items():
        routes[name] = np.where(pred > policy[name], routes[CORE], routes[CPU])


def evaluate(p, texts, regressors, policy):
    d, split, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    names, pools = test_rosters(d, split, prepared, family)
    rosters = {}
    for name, ids, y in pools:
        order = ids.argsort()
        rosters[name] = ([names[m] for m in ids[order]], y[order])
    q = p.study["confirmation"]
    nets = encoders(p, q, True)
    mass = np.bincount(p.dom[p.bank("study")]) / len(p.bank("study"))
    summary, paired, details = [], [], []
    for k in BUDGETS:
        runs = {name: [] for name in rosters}
        for seed, support in zip(p.study["seeds"], p.study["panels"]):
            panel = prefix(p, support, k)
            p.check(panel, q)
            observed = [(n, nm, y[:, panel]) for n, (nm, y) in rosters.items()]
            for name, y, cpu in cpu_panel(p, texts, panel, q, int(seed), observed):
                assert np.isfinite(y).all()
                by_domain = np.stack(
                    [y[:, p.dom[panel] == i].mean(1) for i in range(5)]
                )
                fixed = (mass @ by_domain).argmax()
                near = cpu.max(0) - cpu <= 1e-6
                for net_seed, (models, gate) in nets.items():
                    r, f, blends = scores(models, gate, p, panel, y, cpu)
                    decide(regressors, policy[k], r, f, blends)
                    r["fixed"] = np.full(len(q), fixed)
                    runs[name].append((seed, net_seed, r, near))
            print("panel", k, seed, flush=True)
        for name, records in runs.items():
            truth = rosters[name][1][:, q]
            summarize(
                name, k, records, truth, p.dom[q], p.group[q], summary, paired, details
            )
    for file, rows in (
        ("summary", summary),
        ("paired", paired),
        ("per_panel", details),
    ):
        pd.DataFrame(rows).to_csv(
            REPORT / f"{file}.csv", index=False, float_format="%.8f"
        )


def summarize(dataset, k, runs, truth, dom, group, summary, paired, details):
    assert np.isfinite(truth).all()
    names = list(runs[0][2])
    choices = np.array([[r[name] for _, _, r, _ in runs] for name in names])
    hits = truth[choices, np.arange(len(dom))].astype(float)
    n = len(SEEDS)
    panel_hits = hits.reshape(len(names), -1, n, len(dom)).mean(2)
    assert panel_hits.shape[1] == 15
    _, micro = bootstrap(panel_hits, dom, group)
    cond = {"dataset": dataset, "k": k}
    ties = np.stack([run[-1] for run in runs[::n]])
    tie_accuracy = ((ties * truth).sum(1) / ties.sum(1)).mean()
    for i, name in enumerate(names):
        score = hits[i].mean(1).reshape(-1, n)
        shuffle = pool_outcomes(choices[i], truth, dom)["shuffled"]
        summary.append(
            dict(
                **cond,
                method=name,
                micro=score.mean(),
                macro=np.mean([hits[i][:, dom == d].mean() for d in np.unique(dom)]),
                panel_sd=score.mean(1).std(ddof=1),
                seed_sd=score.mean(0).std(ddof=1),
                shuffle_gain=(hits[i] - shuffle).mean(),
                near_tie_rate=(ties.sum(1) > 1).mean() if name == CPU else None,
                random_tie_micro=tie_accuracy if name == CPU else None,
            )
        )
        for j, (panel, seed, _, _) in enumerate(runs):
            details.append(
                dict(
                    **cond, panel=panel, seed=seed, method=name, micro=hits[i, j].mean()
                )
            )
        refs = [CPU, CORE, "fixed", "pure", "blend", "gap", "linear", GATE, ALPHA]
        for ref in refs if name == "switch" else ["fixed"]:
            if name == ref:
                continue
            j = names.index(ref)
            delta = hits[i] - hits[j]
            lo, hi = np.quantile(micro[i] - micro[j], [0.025, 0.975])
            paired.append(
                dict(
                    **cond,
                    method=name,
                    reference=ref,
                    micro_gain=delta.mean(),
                    low=lo,
                    high=hi,
                    wins=(panel_hits[i].mean(1) > panel_hits[j].mean(1)).sum(),
                    rescues=(delta > 0).sum(1).mean(),
                    harms=(delta < 0).sum(1).mean(),
                )
            )
    print(dataset, k, dict(zip(names, hits.mean((1, 2)).round(5))), flush=True)


if __name__ == "__main__":
    setup("cuda")
    ART.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    protocol = Protocol()
    text = panel_text(protocol.ids, ROOT / "data/raw")
    names = (
        pd.read_csv(ROOT / "data/raw/model_order.csv").set_index("model_id").model_name
    )
    with threadpool_limits(limits=2):
        trained = learn(protocol, text, names)
        joblib.dump(trained, ART / "switch.joblib")
        evaluate(protocol, text, *trained)
