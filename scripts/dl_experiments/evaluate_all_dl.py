"""Frozen-checkpoint evaluation. Test grades are opened only by this entry point."""

import argparse
from collections import defaultdict
from functools import lru_cache
import importlib.util
import json
from time import perf_counter

from train_residual_distilled import restore_student
from train_vset_encoder import load_vset, setup
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from coldstart.distilled_text import tokenize
from coldstart.dl_router.data_bridge import (
    ARCHIVE,
    BASE,
    BUDGETS,
    CONF,
    OUT,
    Protocol,
    RELEASE,
    REPORT,
    ROOT,
    SEEDS,
    comparison,
    interval,
)
from coldstart.dl_router.distilled_residual import ConfidenceGateMLP, encode_text, zscore
from coldstart.dl_router.set_encoder import BETAS, history_stats
from confirm_external_panels import native_checkpoints, llmrouterbench, xroutebench
from evaluate_capability_router import input_context, known_choices, metrics, paired_gain, test_rosters
from fit_roster_panel import fit_pool, predict
from panel_capabilities import panel_text
from replicate_release_panels import grades

CPU, EMB, KNOWN = "CPU-18D", "EmbedLLM-k", "EmbedLLM-known"
CORE, STAND, HYBRID = "VSet-MPNet", "VSet+LoRA-Distilled", "CPU-18D + DL Residual Gate"
FIXED, CV = "CPU-18D + fixed alpha", "CPU-18D + panel-CV semantic residual"
METHODS = (CPU, EMB, KNOWN, CORE, STAND, HYBRID)


def gpu(x):
    return torch.as_tensor(x, device="cuda")


@lru_cache(maxsize=1)
def upstream():
    spec = importlib.util.spec_from_file_location("native_textmf_dl", BASE / "release112/upstream_mf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def native(x, y, q, epochs=50):
    return next(native_checkpoints(upstream(), x, y, q, [], (epochs,), device="cuda"))[1][0]


def features(track, dataset, texts, variant, seed, ids):
    folder = OUT / f"student_{track}"
    path = folder / f"{variant}_{seed}_{dataset}.npz"
    if not path.exists():
        net, _ = restore_student(track, seed, variant)
        seq, pad = tokenize(texts, 256)
        h, skill = encode_text(net, seq, pad)
        np.savez(path, prompt_ids=ids, pooled=h, skills=skill)
    with np.load(path) as f:
        assert np.array_equal(f["prompt_ids"], ids)
        return gpu(f["skills"])


class Frozen:
    def __init__(self, track, dataset, texts, x, ablate, ids):
        self.x = gpu(x)
        self.networks, self.gates, self.features = {}, {}, {}
        self.track = track
        for seed in SEEDS:
            for variant in ("pma", "joint", "bce", "deepsets", "frozen") if ablate else ("pma", "joint"):
                self.networks[seed, variant] = load_vset(track, seed, variant)
                if variant in ("joint", "frozen"):
                    self.features[seed, variant] = features(track, dataset, texts, variant, seed, ids)
            cp = torch.load(
                OUT / f"student_{track}" / f"gate_{seed}.pt", map_location="cpu", weights_only=True
            )
            gate = ConfidenceGateMLP().cuda()
            gate.load_state_dict(cp["weights"])
            self.gates[seed] = gate.eval(), cp["alpha"]

    @torch.no_grad()
    def routes(self, seed, s, q, domain, history, observed, cpu, ablate):
        result = {CPU: cpu.argmax(0)}
        stats = None if history is None else history_stats(gpu(history))
        d = None if domain is None else gpu(domain)
        y = gpu(observed)
        base = gpu(cpu.astype(np.float32))
        diag = {}
        for variant, label in (
            ("pma", CORE),
            ("joint", STAND),
            ("deepsets", "DeepSets"),
            ("bce", "BCE-only"),
            ("frozen", "VSet+frozen-MPNet student"),
        ):
            if not ablate and variant not in ("pma", "joint"):
                continue
            net, cp = self.networks[seed, variant]
            x = self.features.get((seed, variant), self.x)
            profile = net.encode(x[s], d, stats, y)
            query = net.questions(x[q])
            mean, std = net.scores(profile, query)
            score = mean - cp["beta"] * std
            result[label] = score.argmax(0).cpu().numpy()
            if variant == "pma":
                diag = dict(
                    posterior_sigma=(profile[1] * 0.5).exp().mean().item(),
                    score_sd=std.gather(0, score.argmax(0, keepdim=True))[0].cpu().numpy(),
                    beta=cp["beta"],
                )
                if ablate:
                    for beta in BETAS:
                        result[f"VSet beta={beta:g}"] = (mean - beta * std).argmax(0).cpu().numpy()
            if variant == "joint":
                gate, alpha = self.gates[seed]
                result[HYBRID] = gate(base, score, std, query[2]).argmax(0).cpu().numpy()
                result[FIXED] = (zscore(base) + alpha * zscore(score)).argmax(0).cpu().numpy()
        return result, diag


class Tables:
    def __init__(self):
        self.rows = defaultdict(list)
        self.runs = defaultdict(list)

    def panel(self, key, domain, group, truth, panel, routes):
        assert np.isfinite(truth).all()
        self.runs[key].append((panel, routes, domain, group, truth))

    def summarize(self):
        for (dataset, stage, k), runs in self.runs.items():
            panels = np.array([v[0] for v in runs])
            _, _, dom, group, y = runs[0]
            unique = np.unique(panels)
            condition = dict(dataset=dataset, split=stage, k=k, questions=len(dom), panels=len(unique))
            hits = {}
            for name in runs[0][1]:
                route = np.stack([r[1][name] for r in runs])
                all_hit = y[route, np.arange(len(dom))]
                hit = np.stack([all_hit[panels == i].mean(0) for i in unique])
                hits[name] = hit
                use = metrics(route, y, dom)
                low = interval(hit, dom, group)
                row = dict(
                    **condition,
                    method=name,
                    macro=use["macro"],
                    micro=use["micro"],
                    top_share=use["top_share"],
                    mean_models_used=np.mean([len(np.unique(r)) for r in route]),
                    **low,
                )
                if k == 200 and (name in METHODS or name in (CV, FIXED)):
                    self.rows["summary_table"].append(
                        dict(row, method="EmbedLLM-200" if name == EMB else name)
                    )
                if dataset in ("audited_13", "expanded_37") and stage == "confirmation":
                    if name in (CPU, EMB, CORE, STAND, HYBRID):
                        self.rows["budget_curve"].append(row)
                    if name not in (EMB, KNOWN):
                        self.rows["ablation_table"].append(dict(row, kind="method"))
            for name, hit in hits.items():
                refs = (CPU, EMB, KNOWN) if k == 200 or name in (CORE, STAND, HYBRID) else (CPU,)
                for ref in refs:
                    if ref == name or ref not in hits:
                        continue
                    diff = hit - hits[ref]
                    observed = np.stack(
                        [
                            y[r[1][name], np.arange(len(dom))] - y[r[1][ref], np.arange(len(dom))]
                            for r in runs
                        ]
                    )
                    self.rows["paired_comparisons"].append(
                        dict(
                            **condition,
                            method=f"EmbedLLM-{k}" if name == EMB else name,
                            reference=f"EmbedLLM-{k}" if ref == EMB else ref,
                            **comparison(hit, hits[ref], dom, group),
                            wins=int((diff.mean(1) > 0).sum()),
                            rescues=(observed > 0).sum(1).mean(),
                            harms=(observed < 0).sum(1).mean(),
                        )
                    )
        self.runs.clear()


def cpu_scores(text, domains, names, observed, panel, query, seed):
    pool, _ = fit_pool(None, domains[panel], observed, text[panel], panel, names, seed, text_only=True)
    return predict(pool, None, text[query])


def five_tasks(p, track, tables):
    d, s, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    names, rosters = test_rosters(d, s, prepared, family)
    texts = panel_text(p.ids, ROOT / "data/raw")
    main = track == "main"
    panels = (
        {seed: p.support(track, seed) for seed in SEEDS}
        if main
        else dict(zip(p.study["seeds"], p.study["panels"]))
    )
    stages = (
        ["confirmation", "previous_test"] if main else ["novel", "active", "coverage", "confirmation"]
    )
    parts = p.parts if main else p.study
    q = np.concatenate([parts[k] for k in stages])
    frozen = Frozen(track, "five_tasks", texts, d.embeddings, main, p.ids)
    for roster, models, all_y in rosters:
        order = models.argsort()
        mids, y = models[order], all_y[order]
        model_names = [names[i] for i in mids]
        complete = np.isfinite(y[:, q]).all(0)
        with np.load(CONF / "embedllm_known_ids.npz") as f:
            known = known_choices(f, d, mids, q, (11,))[0][0].copy()
        if not main:
            with np.load(CONF / "nominal-replication/original.npz") as f:
                withheld = ~np.isin(q, parts["confirmation"])
                known[withheld] = (
                    f["weight"][mids] @ d.embeddings[q[withheld]].T + f["bias"][mids, None]
                ).argmax(0)
        for panel_seed, support in panels.items():
            for k in BUDGETS if main else (200,):
                panel = support[:k]
                observed = y[:, panel]
                assert np.isfinite(observed).all()
                if main and k in (120, 200):
                    with np.load(
                        CONF / f"strict_panels/{roster}_panel-text-{k}_{panel_seed}.npz"
                    ) as cached:
                        assert np.array_equal(cached["model_ids"], mids)
                        assert np.array_equal(cached["prompt_ids"], p.ids[q])
                        cpu = cached["scores"]
                else:
                    cpu = cpu_scores(texts, p.dom, model_names, observed, panel, q, int(panel_seed))
                if main:
                    control = native(p.x[panel], observed, p.x[q])
                else:
                    file = (
                        CONF
                        / f"nominal-replication/equal-200/{roster}/native-interleaved_{panel_seed}.npz"
                    )
                    with np.load(file) as f:
                        assert np.array_equal(f["panel"], p.ids[panel]) and np.array_equal(
                            f["queries"], p.ids[q]
                        )
                        assert np.array_equal(f["model_ids"], mids)
                        control = f["deterministic"]
                for seed in (panel_seed,) if main else SEEDS:
                    h = d.labels[np.ix_(s.train_models, panel)] if main else None
                    routes, diag = frozen.routes(seed, panel, q, p.dom[panel], h, observed, cpu, main)
                    routes.update({EMB: control, KNOWN: known})
                    for stage in stages:
                        ix = np.flatnonzero(np.isin(q, parts[stage]) & complete)
                        # All methods see the same ordered queries and complete candidate grades.
                        subset = {n: r[ix] for n, r in routes.items()}
                        tables.panel(
                            (roster, stage if main else "study_" + stage, k),
                            p.dom[q[ix]],
                            p.group[q[ix]],
                            y[:, q[ix]],
                            panel_seed,
                            subset,
                        )
                        if main and stage == "confirmation":
                            uncertainty = diag["score_sd"][ix]
                            for level, part in enumerate(np.array_split(uncertainty.argsort(), 3)):
                                correct = y[subset[CORE][part], q[ix[part]]]
                                tables.rows["ablation_table"].append(
                                    dict(
                                        kind="uncertainty",
                                        dataset=roster,
                                        split=stage,
                                        k=k,
                                        seed=seed,
                                        method=CORE,
                                        beta=diag["beta"],
                                        tertile=level + 1,
                                        posterior_sigma=diag["posterior_sigma"],
                                        score_sd=uncertainty[part].mean(),
                                        micro=correct.mean(),
                                        questions=len(part),
                                    )
                                )
            print(track, roster, panel_seed, flush=True)
        tables.summarize()


def panel_folds(panel, y, domains, names, texts, seed):
    from sklearn.model_selection import StratifiedKFold

    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(panel, domains[panel]))
    cpu_oof = np.empty_like(y)
    for tr, va in folds:
        cpu_oof[:, va] = cpu_scores(texts, domains, names, y[:, tr], panel[tr], panel[va], seed)
    return folds, cpu_oof


def semantic_cv(skills, panel, query, y, domains, seed, base, folds, cpu_oof):
    """Three-fold panel-only residual. All out-of-fold errors use measured panel cells."""
    from scipy.spatial.distance import cdist
    from sklearn.preprocessing import normalize
    from sklearn.utils.extmath import randomized_svd

    def shift(a, b):
        center = skills[a].mean(0)
        _, _, axes = randomized_svd(skills[a] - center, 16, random_state=seed)
        support = normalize((skills[a] - center) @ axes.T)
        cross = normalize((skills[b] - center) @ axes.T)
        gram = np.exp(-cdist(support, support, "sqeuclidean"))
        target = y[:, [lookup[i] for i in a]]
        means = np.column_stack([target[:, domains[a] == j].mean(1) for j in np.unique(domains[a])])
        remap = np.searchsorted(np.unique(domains[a]), domains[a])
        residual = target - means[:, remap]
        weight = np.linalg.solve(gram + np.eye(len(a)), residual.T)
        return (np.exp(-cdist(cross, support, "sqeuclidean")) @ weight).T

    lookup = {v: i for i, v in enumerate(panel)}
    neural_oof = np.empty_like(y)
    for tr, va in folds:
        neural_oof[:, va] = shift(panel[tr], panel[va])
    error = y - cpu_oof
    error -= error.mean(0)
    neural_oof -= neural_oof.mean(0)
    scale = np.clip((neural_oof * error).sum() / max((neural_oof**2).sum(), 1e-8), 0, 1.5)
    return (base + scale * shift(panel, query)).argmax(0)


def release(p, tables):
    p.bank("release")
    with (
        np.load(RELEASE / "panels.npz") as f,
        np.load(RELEASE / "routes.npz") as saved,
        np.load(ARCHIVE) as raw,
    ):
        panels = {k: f[k] for k in ("coverage", "control")}
        qid, cut = saved["prompts"], int(saved["fresh_count"])
        bank = np.unique(np.concatenate([v.ravel() for v in panels.values()]))
        ids = np.r_[bank, qid]
        assert len(np.unique(ids)) == len(ids)
        x, domain, groups = (raw[k][ids] for k in ("embeddings", "benchmark_ids", "group_ids"))
        old = {k: saved[k] for k in panels}
    train_truth = grades("train.csv", np.r_[bank, qid[:cut]])
    truth = np.column_stack((train_truth[:, len(bank) :], grades("test.csv", qid[cut:])))
    query = np.arange(len(bank), len(ids))
    texts = panel_text(ids, ROOT / "data/raw")
    models = pd.read_csv(ROOT / "data/raw/model_order.csv").sort_values("model_id").model_name.to_numpy()
    frozen = Frozen("release", "release112", texts, x, False, ids)
    full = []
    for path, order in (
        (RELEASE / "original.npz", qid[:cut]),
        (BASE / "release112/original.npz", qid[cut:]),
    ):
        with np.load(path) as f:
            assert np.array_equal(f["prompt_ids"], order)
            full.append(f["deterministic"].ravel())
    known = np.concatenate(full)
    for name, design in panels.items():
        for j, support in enumerate(design):
            seed = 8800 + j
            panel = np.searchsorted(bank, support)
            observed = train_truth[:, panel]
            cpu = cpu_scores(texts, domain, models, observed, panel, query, seed)
            assert np.array_equal(cpu.argmax(0), old[name][j])
            if name == "coverage":
                with np.load(RELEASE / f"matched-native-interleaved/{seed}.npz") as f:
                    assert np.array_equal(f["probe_ids"], support) and np.array_equal(f["query"], qid)
                    control = f["choices"][0]
            else:
                control = native(x[panel], observed, x[query])
            folds, cpu_oof = panel_folds(panel, observed, domain, models, texts, seed)
            for model_seed in SEEDS:
                routes, _ = frozen.routes(model_seed, panel, query, None, None, observed, cpu, False)
                routes.update(
                    {
                        EMB: control,
                        KNOWN: known,
                        CV: semantic_cv(
                            frozen.features[model_seed, "joint"].cpu().numpy(),
                            panel,
                            query,
                            observed,
                            domain,
                            seed,
                            cpu,
                            folds,
                            cpu_oof,
                        ),
                    }
                )
                for part, ix in (("official", np.arange(cut, len(qid))), ("reserve", np.arange(cut))):
                    tables.panel(
                        ("release_112", name + "_" + part, 200),
                        domain[query[ix]],
                        groups[query[ix]],
                        truth[:, ix],
                        seed,
                        {k: v[ix] for k, v in routes.items()},
                    )
            print("release_112", name, seed, flush=True)
        tables.summarize()


def external(dataset, reader, tables):
    models, _, x, text, d, y, xx, qq, dd, truth, orders = reader()
    query = np.arange(len(x), len(x) + len(xx))
    all_x, domain, texts = np.vstack((x, xx)), np.r_[d, dd], np.concatenate((text, qq))
    frozen = Frozen("main", dataset, texts, all_x, False, np.arange(len(all_x)))
    known = native(x, y, xx)
    for seed, panel in orders.items():
        observed = y[:, panel]
        cpu = cpu_scores(texts, domain, models, observed, panel, query, seed)
        routes, _ = frozen.routes(seed, panel, query, None, None, observed, cpu, False)
        routes.update({EMB: native(x[panel], observed, xx), KNOWN: known})
        tables.panel((dataset, "external", 200), dd, query, truth, seed, routes)
    tables.summarize()


def rl_eval(p, tables):
    from coldstart.dl_router.rl_prober import (
        DuelingDoubleDQN,
        PosteriorState,
        ProbeDeck,
        STOP,
        reference_bank,
    )
    from pilot_routing_acquisition import expected_switch_value

    d, s, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    _, rosters = test_rosters(d, s, prepared, family)
    bank = p.bank("main")
    dom = p.dom[bank]
    hist = p.training_grades("main")
    incumbent = np.flatnonzero(p.models["train"] == 50)[0]
    cap = 200
    for roster, ids, labels in rosters:
        order = ids.argsort()
        labels = labels[order]
        ids = ids[order]
        test = p.parts["confirmation"]
        test = test[np.isfinite(labels[:, test]).all(0)]
        query_dom = p.dom[test]
        for mode in ("pool", "add_one"):
            results = defaultdict(list)
            for seed in SEEDS:
                net, cp = load_vset("main", seed, "pma")
                ref = reference_bank(dom, seed, np.flatnonzero(np.isin(bank, p.support("main", seed))))
                eligible = np.setdiff1d(np.flatnonzero(np.isfinite(labels[:, bank]).all(0)), ref)
                frozen = PosteriorState(net, cp["beta"], gpu(p.x[bank]), gpu(dom), ref)
                query = net.questions(gpu(p.x[test]))
                difficulty = (hist if mode == "pool" else np.delete(hist, incumbent, 0)).mean(0)
                models = []
                for cost in (0.0005, 0.0015, 0.003):
                    agent = DuelingDoubleDQN().cuda().eval()
                    cp_rl = torch.load(
                        OUT / f"rl/{mode}_{cost}_{seed}.pt", map_location="cpu", weights_only=True
                    )
                    agent.load_state_dict(cp_rl["weights"])
                    models.append((cost, agent))
                for j in range(1 if mode == "pool" else len(ids)):
                    if mode == "pool":
                        bank_y, truth = labels[:, bank], labels[:, test]
                    else:
                        bank_y = np.stack((hist[incumbent], labels[j, bank]))
                        truth = np.stack((d.labels[s.train_models[incumbent], test], labels[j, test]))

                    def deck():
                        return ProbeDeck(
                            dom, difficulty, eligible, np.random.default_rng(seed + int(ids[j]) * 97)
                        )

                    def observe(cards, pos, previous):
                        return frozen.observe(
                            gpu(pos[None]),
                            gpu(bank_y[:, pos][None]),
                            gpu(difficulty[pos][None]),
                            gpu(cards.bucket[pos][None]),
                            previous,
                        )

                    def hit(profile):
                        score, _ = frozen.score(profile, query)
                        route = score[0].argmax(0).cpu().numpy()
                        return truth[route, np.arange(len(route))], route

                    cards = deck()
                    cache = {}

                    def balanced(k):
                        if k not in cache:
                            cache[k] = hit(observe(cards, cards.balanced[:k], None)[1])
                        return cache[k]

                    # The EVPI control probes a balanced prefix and stops when the estimated
                    # gain from perfect information on the reference falls below 0.0003.
                    for k in range(10, 201, 5):
                        _, profile, leaders, _ = observe(cards, cards.balanced[:k], None)
                        score, std = frozen.score(profile, frozen.ref)
                        ref_skill, ref_bias, ref_dom = frozen.ref
                        mean = profile[0] @ ref_skill.T + profile[2] @ ref_dom.softmax(-1).T
                        prob = (mean + ref_bias).sigmoid().gather(1, leaders)[0]
                        error = std.gather(1, leaders)[0] * prob * (1 - prob)
                        evpi = expected_switch_value(
                            (prob[0] - prob[1]).cpu().numpy(), error.square().sum(0).sqrt().cpu().numpy()
                        ).mean()
                        if evpi <= 0.0003 or k == cap:
                            evpi_k = k
                            evpi_hit = hit(profile)
                            break
                    for cost, agent in models:
                        torch.cuda.synchronize()
                        start = perf_counter()
                        current = deck()
                        pos = current.warm
                        previous = None
                        while True:
                            state, profile, previous, _ = observe(current, pos, previous)
                            if len(pos) == cap:
                                break
                            action = int(agent(state, gpu([current.valid()])).argmax())
                            if action == STOP:
                                break
                            pos = np.r_[pos, current.draw(action)]
                        torch.cuda.synchronize()
                        onboard_ms = 1000 * (perf_counter() - start) / len(truth)
                        start = perf_counter()
                        rl_hit = hit(profile)
                        infer_ms = 1000 * (perf_counter() - start) / len(test)
                        tables.rows["latency_vram"].append(
                            dict(
                                kind="probing",
                                dataset=roster,
                                method="DQN",
                                mode=mode,
                                cost=cost,
                                seed=seed,
                                batch=len(test),
                                onboard_ms_per_model=onboard_ms,
                                infer_ms_per_query=infer_ms,
                                probes=len(pos),
                                input="cached MPNet and reference features",
                            )
                        )
                        for method, num, (correct, route) in (
                            ("DQN", len(pos), rl_hit),
                            ("Balanced Random", len(pos), balanced(len(pos))),
                            ("EVPI", evpi_k, evpi_hit),
                            ("Fixed-200", 200, balanced(200)),
                        ):
                            results[cost, method].append((seed, num, correct, route))
                            tables.rows["rl_probing_summary"].append(
                                dict(
                                    kind="run",
                                    dataset=roster,
                                    mode=mode,
                                    cost=cost,
                                    method=method,
                                    seed=seed,
                                    newcomer="pool" if mode == "pool" else int(ids[j]),
                                    mean_probes=num,
                                    saved_fraction=1 - num / 200,
                                    micro=correct.mean(),
                                    macro=np.mean(
                                        [correct[query_dom == n].mean() for n in np.unique(query_dom)]
                                    ),
                                )
                            )
            for (cost, name), runs in results.items():

                def by_seed(entries):
                    return np.stack(
                        [np.mean([r[2] for r in entries if r[0] == seed], 0) for seed in SEEDS]
                    )

                hit_by_seed = by_seed(runs)
                num = np.mean([v[1] for v in runs])
                row = dict(
                    kind="summary",
                    dataset=roster,
                    mode=mode,
                    cost=cost,
                    method=name,
                    mean_probes=num,
                    saved_fraction=1 - num / 200,
                    micro=hit_by_seed.mean(),
                    macro=np.mean([hit_by_seed[:, query_dom == j].mean() for j in np.unique(query_dom)]),
                    top_share=np.mean([np.bincount(r[3]).max() / len(test) for r in runs]),
                    mean_models_used=np.mean([len(np.unique(r[3])) for r in runs]),
                    **interval(hit_by_seed, query_dom, p.group[test]),
                )
                for ref, key in (
                    ("Balanced Random", "random"),
                    ("EVPI", "evpi"),
                    ("Fixed-200", "fixed"),
                ):
                    other = results[cost, ref]
                    stats = paired_gain(hit_by_seed, by_seed(other), query_dom)
                    row.update({key + "_" + k: v for k, v in stats.items()})
                    delta = np.stack([r[2] - o[2] for r, o in zip(runs, other)])
                    row[key + "_rescues"] = (delta > 0).sum(1).mean()
                    row[key + "_harms"] = (delta < 0).sum(1).mean()
                tables.rows["rl_probing_summary"].append(row)
            print("RL evaluation", roster, mode, flush=True)


def efficiency(p, tables):
    import gc
    from coldstart.distilled_text import BACKBONE, REVISION, batch_ids
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    rows = tables.rows["latency_vram"]
    for path in sorted(OUT.glob("*/*.pt")):
        cp = torch.load(path, map_location="cpu", weights_only=True)
        rows.append(
            dict(
                kind="training",
                method=path.parent.name + "/" + path.stem,
                seed=path.stem.split("_")[-1],
                train_seconds=cp["train_seconds"],
                teacher_seconds=cp.get("teacher_seconds"),
                peak_vram_mib=cp.get("peak_vram_mib"),
                best_step=cp.get("best_step"),
                beta=cp.get("beta"),
                epochs=cp.get("epochs"),
                episodes=cp.get("episodes"),
                completed_steps=cp.get("completed_steps"),
                dev_macro=cp.get("dev_macro"),
                train_questions=cp.get("train_questions"),
            )
        )
    d, s, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    names, rosters = test_rosters(d, s, prepared, family)
    _, mids, y = rosters[0]
    order = mids.argsort()
    panel, query = p.support("main", 11), p.parts["confirmation"]
    y = y[np.ix_(order, panel)]
    support, qq = np.split(panel_text(p.ids[np.r_[panel, query]], ROOT / "data/raw"), [len(panel)])
    model_names = [names[i] for i in mids[order]]
    stats = history_stats(gpu(d.labels[np.ix_(s.train_models, panel)]))
    dom, grades_tensor = gpu(p.dom[panel]), gpu(y)
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE, revision=REVISION, local_files_only=True)

    def tokens(text):
        raw = tokenizer(list(text), add_special_tokens=False, truncation=False, verbose=False)[
            "input_ids"
        ]
        return [
            [
                tokenizer.cls_token_id,
                *(r if len(r) <= 254 else r[:101] + r[-153:]),
                tokenizer.sep_token_id,
            ]
            for r in raw
        ]

    def clock(call):
        torch.cuda.synchronize()
        begin = perf_counter()
        result = call()
        torch.cuda.synchronize()
        return result, (perf_counter() - begin) * 1000

    variants = {
        CORE: "pma",
        STAND: "joint",
        HYBRID: "joint",
        FIXED: "joint",
        "DeepSets": "deepsets",
        "BCE-only": "bce",
        "VSet+frozen-MPNet student": "frozen",
    }
    for name in (CPU, *variants, "EmbedLLM-200", KNOWN):
        distilled = variants.get(name) in ("joint", "frozen")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pool = encoder = profile = None
        if name != CPU and not distilled:
            encoder = SentenceTransformer(
                BACKBONE, revision=REVISION, device="cuda", local_files_only=True
            )
        if distilled:
            student, _ = restore_student("main", 11, variants[name])
        if name in variants:
            net, cp = load_vset("main", 11, variants[name])
        if name == KNOWN:
            with np.load(CONF / "embedllm_known_ids.npz") as known:
                projection, bias = gpu(known["projection"]), gpu(known["bias"])
                known_profiles = gpu(known["profiles"][np.searchsorted(known["model_ids"], mids[order])])
        native_model = None
        if name in (HYBRID, FIXED):
            gate = ConfidenceGateMLP().cuda().eval()
            gate_cp = torch.load(OUT / "student_main/gate_11.pt", weights_only=True)
            gate.load_state_dict(gate_cp["weights"])

        def feature(text):
            if not distilled:
                return encoder.encode(
                    list(text), batch_size=64, convert_to_tensor=True, show_progress_bar=False
                )
            seq = tokens(text)
            result = torch.empty((len(seq), 32), device="cuda")
            order = np.argsort([len(v) for v in seq])
            for i in range(0, len(seq), 64):
                ix = order[i : i + 64]
                data = batch_ids(seq, ix, tokenizer.pad_token_id, "cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    result[ix] = student(data["input_ids"], data["attention_mask"].bool())[1].float()
            return result

        def onboard():
            nonlocal pool, profile, native_model
            if name in (CPU, HYBRID, FIXED):
                pool, _ = fit_pool(
                    None, p.dom[panel], y, support, p.ids[panel], model_names, 11, text_only=True
                )
            if name in variants:
                profile = net.encode(feature(support), dom, stats, grades_tensor)
            if name == "EmbedLLM-200":
                # Reuse the upstream training loop with an empty query set to time fitting alone.
                from types import SimpleNamespace

                def text_mf(*args):
                    nonlocal native_model
                    native_model = upstream().TextMF(*args)
                    return native_model

                vectors = feature(support).cpu().numpy()
                with torch.enable_grad():
                    next(
                        native_checkpoints(
                            SimpleNamespace(TextMF=text_mf),
                            vectors,
                            y,
                            vectors[:0],
                            [],
                            (50,),
                            device="cuda",
                        )
                    )
                native_model.eval()

        _, on_ms = clock(onboard)

        def score(text):
            if name in (CPU, HYBRID, FIXED):
                base = predict(pool, None, text)
                if name == CPU:
                    return base.argmax(0)
            if name == KNOWN:
                return (known_profiles @ (feature(text) @ projection.T + bias).T).argmax(0)
            if name == "EmbedLLM-200":
                factors = native_model.P.weight * native_model.classifier.weight.diff(dim=0)
                return (factors @ native_model.text_proj(feature(text)).T).argmax(0)
            q = net.questions(feature(text))
            mean, std = net.scores(profile, q)
            pred = mean - cp["beta"] * std
            if name == HYBRID:
                pred = gate(gpu(base.astype(np.float32)), pred, std, q[2])
            if name == FIXED:
                pred = zscore(gpu(base.astype(np.float32))) + gate_cp["alpha"] * zscore(pred)
            return pred.argmax(0)

        score(qq[:16])
        for count in (16, len(qq)):
            _, ms = clock(lambda: score(qq[:count]))
            rows.append(
                dict(
                    kind="online",
                    dataset="audited_13",
                    method=name,
                    batch=count,
                    onboard_ms_per_model=on_ms / len(mids) if name != KNOWN else np.nan,
                    infer_ms_per_query=ms / count,
                    peak_vram_mib=(torch.cuda.max_memory_allocated() / 2**20 if name != CPU else 0),
                    memory_scope="PyTorch allocated",
                    input="raw text; loaded weights",
                )
            )
        if name in variants:
            del net
        if distilled:
            del student
        encoder = native_model = pool = profile = None
        if name in (HYBRID, FIXED):
            gate = gate_cp = None
    old = ROOT / "reports/routing/capability/confirmation"
    for filename in (
        "serving_full_ensemble_cautious_13.json",
        "serving_batch48_audited_13_conditional.json",
    ):
        measured = json.loads((old / filename).read_text())
        rows.append(
            dict(
                kind="published",
                method=measured["method"],
                dataset=measured["roster"],
                batch=48,
                infer_ms_per_query=1000 * measured["cold_wall_seconds"] / 48,
                peak_vram_mib=measured["board_peak_MiB"],
                memory_scope="whole board",
                input="published cold raw-text run",
            )
        )


def report(frames):
    s, pairs, rl, l = (
        frames[k] for k in ("summary_table", "paired_comparisons", "rl_probing_summary", "latency_vram")
    )

    def num(v):
        return f"{100 * v:.2f}"

    def gain(r):
        return f"{100 * r.micro_gain:+.2f} [{100 * r.micro_ci_low:+.2f}, {100 * r.micro_ci_high:+.2f}]"

    lines = [
        "# 冷啟動路由的深度學習實驗",
        "",
        "## 資料邊界與比較方式",
        "",
        "所有神經模型都只用 62 個歷史模型。主線使用 10,748 題，選擇 checkpoint、β、固定殘差權重與信心閘門時使用 13 個驗證模型與 3,372 道 development 題。每個 VSet 訓練 4,000 步，每 250 步以 50、100、200 題的平均驗證 macro 選擇 checkpoint 與 β。訓練階段按指定位置讀取嚴格標籤，沒有載入完整標籤矩陣。",
        "",
        "既有 15 份題單來自 study.train，自 6,387 題移除共 2,011 個題組後，獨立訓練集有 4,376 題。依原領域順序分別有 21、3,138、444、735、38 題。驗證用的 200 題在此池內按領域輪流取樣，稀少領域用盡後由其他領域補足。release_112 另外排除官方測試、保留集、control 與 coverage 題單的所有題組，剩 7,469 個訓練題組與 3,109 個驗證題組。兩個受限版本的 NominalResponse 教師也各自在對應乾淨資料上重擬合。六個輔助模型的輸出全來自 development 快取。",
        "",
        "五任務主線每份題單搭配同編號的神經訓練種子。兩項 15-panel 實驗則讓每個訓練種子分別跑過全部 15 份題單，每份題單先平均三次命中率，再按題單及領域內題組雙重抽樣 2,000 次。其他區間按領域分層、成對抽題，條件固定於三個種子。macro 是各領域等權的平均，micro 是全題平均。wins 按每份題單的 micro 增益計算，救回與換錯均為每次部署的平均題數。所有區間均為個別的 95% 區間，未校正多重比較。",
        "",
        "Standalone 與 Hybrid 在推論時只使用題目文字和各模型已回答的探題。跨領域把支援題的五維領域欄設為零，歷史統計採中性值。15-panel 的支援題也使用中性歷史。release 的 CV 版本另用每份面板內的三折預測估計語意殘差的係數。外部兩資料集皆凍結主線網路，僅以既有面板建立新模型的能力表示。",
        "",
        "release_112 的 112 個候選包含共享特徵訓練用的 62 個模型 ID。神經路由器部署時從當次面板建立每個候選的表示。這項實驗檢驗題組隔離下的面板冷啟動，外部基準另檢驗模型池與任務同時更換的表現。",
        "",
        "主線與外部同預算 EmbedLLM 比較使用 50 epochs 的原版 TextMF、相同面板和確定性推論。study 與 release coverage 使用既有的 interleaved 面板內選 epoch 對照。known 為完整資料確定性參考，外部採該資料集完整支援集重擬合 TextMF。擴展 37 模型只計全體均有分數的共同題目。",
        "",
        "## 固定 200 題的結果",
        "",
        "表中準確率單位為 %，差異與區間的單位為百分點。CPU-18D 是規格書對文字核方法的通稱。既有實作保留八個能力方向，每個領域再加一個座標，五任務實際為 13 維，官方十任務為 18 維。完整分流比例、使用模型數、分題單勝場及另外兩個 EmbedLLM 比較均在 CSV。",
        "",
        "| 模型池 | 題組 | 題數 | CPU | VSet | Standalone | Hybrid | Hybrid − CPU [95% CI] | 勝場 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected = pairs[(pairs.k == 200) & (pairs.method == HYBRID) & (pairs.reference == CPU)]
    for r in selected.itertuples():
        sub = s[(s.dataset == r.dataset) & (s.split == r.split)].set_index("method")
        vals = " | ".join(num(sub.loc[m, "micro"]) for m in (CPU, CORE, STAND, HYBRID))
        lines.append(
            f"| {r.dataset} | {r.split} | {r.questions} | {vals} | {gain(r)} | {r.wins}/{r.panels} |"
        )
    lines.extend(
        [
            "",
            "## 低預算、消融與流量集中",
            "",
            "| 模型池 | 探題數 | Standalone − CPU [95% CI] | Hybrid − CPU [95% CI] |",
            "|---|---:|---:|---:|",
        ]
    )
    for (roster, k), rs in pairs[(pairs.split == "confirmation") & (pairs.reference == CPU)].groupby(
        ["dataset", "k"]
    ):
        rs = rs.set_index("method")
        lines.append(f"| {roster} | {k} | {gain(rs.loc[STAND])} | {gain(rs.loc[HYBRID])} |")
    for roster in ("audited_13", "expanded_37"):
        a = (
            frames["ablation_table"]
            .query("kind=='method' and dataset==@roster and k==200")
            .set_index("method")
        )
        core = a.loc[CORE]
        lines.extend(
            [
                "",
                f"{roster} 的 Set Transformer、DeepSets 與移除排序損失的 micro 分別為 {num(core.micro)}%、"
                f"{num(a.loc['DeepSets', 'micro'])}% 與 {num(a.loc['BCE-only', 'micro'])}%。VSet 將 {num(core.top_share)}% 題目派給流量最高的模型，"
                f"每次平均使用 {core.mean_models_used:.1f} 個模型。LoRA 學生與相同架構的凍結骨幹學生分別為 {num(a.loc[STAND, 'micro'])}% 與 "
                f"{num(a.loc['VSet+frozen-MPNet student', 'micro'])}%。固定殘差與學習閘門分別為 {num(a.loc[FIXED, 'micro'])}% 與 {num(a.loc[HYBRID, 'micro'])}%。",
            ]
        )
    pos = int((selected.micro_ci_low > 0).sum())
    neg = int((selected.micro_ci_high < 0).sum())
    lines.extend(
        [
            "",
            f"Hybrid 相對 CPU 的 {len(selected)} 個固定預算比較中，有 {pos} 個區間完全高於零、{neg} 個完全低於零，"
            f"其餘 {len(selected) - pos - neg} 個跨過或接觸零。各題組會重複使用相同模型或題單，這個計數僅描述比較方向。",
        ]
    )
    for r in selected[selected.split.isin(["coverage_official", "coverage_reserve"])].itertuples():
        block = s[(s.dataset == r.dataset) & (s.split == r.split)].set_index("method")
        lines.append(
            f"在 {r.split}，CPU 與完整資料 EmbedLLM 的差距為 {100 * (block.loc[KNOWN, 'micro'] - block.loc[CPU, 'micro']):.2f} pp，"
            f"使用 Hybrid 後差距為 {100 * (block.loc[KNOWN, 'micro'] - block.loc[HYBRID, 'micro']):.2f} pp。"
        )
    lines.extend(
        [
            "",
            "規格引述的 73.16% 屬於先前 replication 的 2,556 題保留集。"
            "本次 coverage/reserve 的 1,503 題重算為 68.66%，與既有 coverage 配對表一致。"
            "同預算 EmbedLLM 也需區分訓練資料順序。原始順序在官方題和此次保留集得 57.21% 與 61.73%，"
            "本表採逐題交錯模型順序的 57.54% 與 62.69%。"
            " [既有兩組題單的定義](../routing/capability/README.md) · "
            "[1,503 題的完整資料基準](../routing/capability/release_confirmation/coverage/paired.csv) · "
            "[同預算原始順序對照](../routing/capability/release_confirmation/coverage/equal_200_paired.csv)",
        ]
    )
    for roster in ("LLMRouterBench", "xRouteBench"):
        block = s[s.dataset == roster].set_index("method")
        row = pairs[(pairs.dataset == roster) & (pairs.method == STAND) & (pairs.reference == CPU)].iloc[
            0
        ]
        lines.extend(
            [
                "",
                f"{roster} 的純神經方法相對 CPU 為 {gain(row)} pp，"
                f"各領域等權時差 {100 * row.macro_gain:+.2f} pp ["
                f"{100 * row.macro_ci_low:+.2f}, {100 * row.macro_ci_high:+.2f}]。"
                f"單一模型最高流量占比為 {num(block.loc[STAND, 'top_share'])}%（CPU 為 {num(block.loc[CPU, 'top_share'])}%）。"
                "外部題目沒有五任務的領域標記，神經方法需從語意推估各模型的相對能力。"
                "CPU 可以直接從該次面板學習領域與題型。兩者對未知題型的依賴不同，本比較不能獨立估計各項因素的因果影響。",
            ]
        )
    lines.extend(
        [
            "",
            "## 主動選題與停考",
            "",
            "Pool 同時替整池候選出題。Add-One 逐一比較 incumbent ID 50 與一名新模型，兩者接受相同探題，表內題數是每個模型的題數。"
            "每個成本各訓練 1,500 回合，固定參考題只提供預測信心，測試時不使用其正解。EVPI 對參考題前兩名的勝率差採高斯近似，沿均衡隨機順序出題，沿用既有 0.0003 門檻。"
            "Balanced Random 每次使用與 DQN 完全相同的題數。",
            "",
            "| 模型池 | 模式 | 每批成本 | 平均題數 | 節省 (%) | micro (%) | 對同題數隨機 Δ [95% CI] |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rl.query("kind=='summary' and method=='DQN'").itertuples():
        lines.append(
            f"| {r.dataset} | {r.mode} | {r.cost} | {r.mean_probes:.1f} | {num(r.saved_fraction)} | {num(r.micro)} | "
            f"{100 * r.random_micro_gain:+.2f} [{100 * r.random_micro_ci_low:+.2f}, {100 * r.random_micro_ci_high:+.2f}] |"
        )
    lines.extend(
        [
            "",
            "## 實測效率",
            "",
            "線上時間包含原始文字編碼。Core A 的準確率使用資料集提供的固定向量，速度測量則從原始文字現算 MPNet。模型權重已載入，GPU 在計時邊界同步。以下是單次實測，沒有延遲分布的區間。"
            "神經方法報 PyTorch 配置峰值，舊重裝備方法為整張顯卡的實測峰值，兩種口徑分欄記錄。共享教師擬合時間另列，以避免在三個種子間重複加總。",
            "",
            "| 方法 | batch | ms / 題 | 冷啟動 ms / 模型 | 峰值 MiB |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in l[l.kind.isin(["online", "published"])].itertuples():
        fit = f"{r.onboard_ms_per_model:.2f}" if pd.notna(r.onboard_ms_per_model) else "—"
        lines.append(
            f"| {r.method} | {int(r.batch)} | {r.infer_ms_per_query:.3f} | {fit} | {r.peak_vram_mib:.0f} |"
        )
    lines.extend(
        [
            "",
            "歷史重裝備計時取自既有的 serving_full_ensemble_cautious_13.json、serving_batch48_audited_13_conditional.json。"
            "此次沒有重新執行輔助 LLM。訓練耗時、β 與最佳步數逐 checkpoint 收錄於 latency_vram.csv。",
        ]
    )
    ablation = frames["ablation_table"]
    lines.extend(["", "## 結果診斷", ""])
    budget = frames["budget_curve"]
    for k in (20, 200):
        b = budget[(budget.dataset == "expanded_37") & (budget.k == k)].set_index("method")
        lines.append(
            f"37 模型池考 {k} 題時，CPU 的 micro 為 {num(b.loc[CPU, 'micro'])}%，"
            f"純神經方法為 {num(b.loc[STAND, 'micro'])}%。兩者分別把 "
            f"{num(b.loc[CPU, 'top_share'])}%、{num(b.loc[STAND, 'top_share'])}% 流量派給當次最常選的模型。"
        )
    lines.extend(
        [
            "",
            "從 20 題增加至 200 題後，CPU 能用面板內交叉驗證分辨同一批候選的專長。"
            "這裡觀察到純神經方法的流量反而更集中，符合共享編碼器偏向辨認整體強者的解釋。"
            "流量與準確率同時變動，這組消融無法單獨判定集中派單是落差的原因。",
            "",
        ]
    )
    for r in selected[selected.split == "study_confirmation"].itertuples():
        lines.append(
            f"在 {r.dataset} 的獨立 15 份題單與同一組 4,985 道確認題上，"
            f"Hybrid 比 CPU 的 micro 差異為 {gain(r)} pp，勝場 {r.wins}/15。"
        )
    lines.append("")
    for roster in ("audited_13", "expanded_37"):
        primary = selected[(selected.dataset == roster) & (selected.split == "confirmation")].iloc[0]
        bin_rows = ablation.query("kind=='uncertainty' and dataset==@roster and k==20")
        bin_error = 1 - bin_rows.groupby("tertile").micro.mean()
        lines.append(
            f"{roster} 每份 200 題面板的 Hybrid 平均救回 {primary.rescues:.1f} 題、"
            f"換錯 {primary.harms:.1f} 題，兩者相抵後得到 {100 * primary.micro_gain:+.2f} pp。"
            f"讓五個領域等權後，差異是 {100 * primary.macro_gain:+.2f} pp，95% 區間 "
            f"[{100 * primary.macro_ci_low:+.2f}, {100 * primary.macro_ci_high:+.2f}]。"
            f"在只有 20 題時，把 VSet 選中模型的預測標準差從小到大分成三組，實際派單失誤率依序為 "
            + "、".join(f"{num(v)}%" for v in bin_error)
            + "。後驗標準差的單位是路由分數，這項比較檢驗它能否替題目排列風險。"
        )
        if bin_error.is_monotonic_decreasing:
            lines.append("三組失誤率隨分數標準差增加而下降。這組低預算資料沒有支持用高標準差標記較容易派錯的題目。")
        lines.append("")
    dqn = rl[(rl.kind == "run") & (rl.method == "DQN")]
    for r in rl[(rl.kind=="summary") & (rl.method=="DQN") & (rl["mode"]=="pool") & (rl.cost==.003)].itertuples():
        lines.append(f"相同的每批成本 0.003，在 {r.dataset} 的 Pool 平均考 {r.mean_probes:.1f} 題，"
                     f"相對同題數隨機的差異為 {100*r.random_micro_gain:+.2f} pp "
                     f"[{100*r.random_micro_ci_low:+.2f}, {100*r.random_micro_ci_high:+.2f}]。")
    for mode in ("pool", "add_one"):
        runs = dqn[dqn["mode"] == mode].mean_probes
        lines.append(
            f"{mode} 的 {len(runs)} 次評估中，{int((runs == 10).sum())} 次暖機後立即停考，"
            f"{int((runs == 200).sum())} 次用滿預算。這兩個端點分別顯示提前停止與持續出題的傾向。"
        )
    training_minutes = l.loc[l.kind == "training", "train_seconds"].sum() / 60
    evaluation_minutes = l.loc[l.kind == "evaluation", "evaluation_seconds"].sum() / 60
    lines.extend(
        [
            "",
            f"交付權重所記錄的模型擬合時間合計 {training_minutes:.1f} 分鐘，"
            f"完整評測的七個階段合計 {evaluation_minutes:.1f} 分鐘。"
            "前者不含作廢試跑、資料讀取、全部特徵匯出或共享教師前處理。",
        ]
    )
    lines.extend(
        [
            "",
            "## 重現命令",
            "",
            "```powershell",
            r"$py = '.\tmp\routing-text-env\Scripts\python.exe'",
            "& $py scripts/dl_experiments/train_vset_encoder.py --seeds 11 23 37 --device cuda",
            "& $py scripts/dl_experiments/train_residual_distilled.py --seeds 11 23 37 --device cuda",
            "& $py scripts/dl_experiments/train_rl_prober.py --seeds 11 23 37 --costs 0.0005 0.0015 0.003 --device cuda",
            "& $py scripts/dl_experiments/evaluate_all_dl.py --device cuda",
            "& $py scripts/dl_experiments/plot_dl_figures.py",
            "```",
        ]
    )
    (REPORT / "DL_EXTENSIONS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    import joblib

    p = Protocol()
    REPORT.mkdir(parents=True, exist_ok=True)
    stages = dict(
        main=lambda t: five_tasks(p, "main", t),
        study=lambda t: five_tasks(p, "study", t),
        release=lambda t: release(p, t),
        llmrouterbench=lambda t: external("LLMRouterBench", llmrouterbench, t),
        xroutebench=lambda t: external("xRouteBench", xroutebench, t),
        rl=lambda t: rl_eval(p, t),
        latency=lambda t: efficiency(p, t),
    )
    records = defaultdict(list)
    for name, fn in stages.items():
        path = OUT / f"evaluation_{name}.joblib"
        if not path.exists():
            tables = Tables()
            start = perf_counter()
            with torch.no_grad():
                if name in ("main", "study", "release", "llmrouterbench", "xroutebench"):
                    # The specified EmbedLLM control fits its own measured panel.
                    with torch.enable_grad():
                        fn(tables)
                else:
                    fn(tables)
            tables.rows["latency_vram"].append(
                dict(kind="evaluation", method=name, evaluation_seconds=perf_counter() - start)
            )
            joblib.dump(dict(tables.rows), path)
        for key, rows in joblib.load(path).items():
            records[key].extend(rows)
        print("completed", name, flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in records.items()}
    for name, frame in frames.items():
        frame.to_csv(REPORT / f"{name}.csv", index=False)
    report(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    setup(parser.parse_args().device)
    with threadpool_limits(limits=2):
        run()
