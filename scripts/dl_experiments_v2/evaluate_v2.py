"""Evaluate frozen policies and paired comparators under the original panel protocols."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

from train_v2_encoder import BUDGETS, Protocol, SEEDS, VARIANTS, setup
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from coldstart.dl_router.data_bridge import (
    ARCHIVE,
    BASE,
    CONF,
    OUT,
    RELEASE,
    ROOT,
    REPORT as V1_REPORT,
)
from coldstart.dl_router.v2_encoder import (
    ART,
    REPORT,
    BETAS,
    bayes_risk,
    gpu,
    load_encoder,
    lora_features,
)
from coldstart.dl_router.v2_gate import gate_inputs, load_gate
from coldstart.dl_router.v2_rl_prober import (
    COSTS,
    INCUMBENTS,
    DuelingDQN43,
    PosteriorStateV2,
    ProbeDeck,
    STOP,
    reference_bank,
)
from panel_capabilities import panel_text
from fit_roster_panel import fit_pool, predict
from evaluate_capability_router import input_context, known_choices, test_rosters
from confirm_external_panels import llmrouterbench, xroutebench
from replicate_release_panels import grades
from run_routing import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED

sys.path.insert(0, str(ROOT / "scripts/dl_experiments"))
import evaluate_all_dl as legacy
from train_vset_encoder import load_vset
from coldstart.dl_router.set_encoder import history_stats
from coldstart.dl_router.distilled_residual import ConfidenceGateMLP, zscore

CPU, EMB, KNOWN = legacy.CPU, legacy.EMB, legacy.KNOWN
CORE, STAND, GATE, ALPHA = (
    "v2_mpnet",
    "v2_lora",
    "BudgetAwareGateMLP",
    "CPU-18D + per-budget alpha",
)
OLD_CORE, OLD_STAND, OLD_GATE = legacy.CORE, legacy.STAND, legacy.HYBRID
MATCH = {
    CORE: OLD_CORE,
    STAND: OLD_STAND,
    GATE: OLD_GATE,
    ALPHA: legacy.FIXED,
    "v2_no_mc": OLD_CORE,
    "v2_no_cross": "DeepSets",
}


class Frozen:
    def __init__(self, track, dataset, x, ids, query, ablate):
        self.ablate = ablate
        self.anchor = dataset == "five_tasks"
        self.models, self.legacy, self.gates = {}, {}, {}
        raw = gpu(x)
        for seed in SEEDS:
            lora = lora_features(track, seed, dataset, ids)
            for name in VARIANTS if ablate else (CORE, STAND):
                model, cp = load_encoder(track, seed, name)
                feat = lora if name == STAND else raw
                self.models[seed, name] = (
                    model,
                    cp["beta"],
                    feat,
                    model.questions(feat[query]),
                )
            for variant, label in (
                ("pma", OLD_CORE),
                ("joint", OLD_STAND),
                ("deepsets", "DeepSets"),
            ):
                if variant == "deepsets" and not ablate:
                    continue
                model, cp = load_vset(track, seed, variant)
                feat = lora[:, 768:].contiguous() if variant == "joint" else raw
                self.legacy[seed, label] = (
                    model,
                    cp["beta"],
                    feat,
                    model.questions(feat[query]),
                )
            old_gate = ConfidenceGateMLP().cuda()
            cp = torch.load(
                OUT / f"student_{track}/gate_{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
            old_gate.load_state_dict(cp["weights"])
            self.gates[seed] = (*load_gate(track, seed), old_gate.eval(), cp["alpha"])

    @torch.no_grad()
    def routes(self, seed, panel, dom, obs, cpu, history=None):
        assert (dom is not None) == self.anchor
        d = None if dom is None else gpu(dom)
        y, base = gpu(obs).float(), gpu(cpu).float()
        gate, alphas, old_gate, alpha = self.gates[seed]
        choices = {CPU: cpu.argmax(0)}
        k = len(panel)
        diag = {}
        for (s, label), (net, beta, x, q) in self.legacy.items():
            if s != seed:
                continue
            h = None if history is None else history_stats(gpu(history))
            mean, std = net.scores(net.encode(x[panel], d, h, y), q)
            score = mean - beta * std
            choices[label] = score.argmax(0).cpu().numpy()
            if label == OLD_STAND:
                choices[OLD_GATE] = (
                    old_gate(base, score, std, q[2]).argmax(0).cpu().numpy()
                )
                choices[legacy.FIXED] = (
                    (zscore(base) + alpha * zscore(score)).argmax(0).cpu().numpy()
                )
        for (s, label), (net, beta, x, q) in self.models.items():
            if s != seed:
                continue
            profile = net.encode(x[panel], d, y)
            mean, std = net.scores(profile, q)
            choices[label] = (mean - beta * std).argmax(0).cpu().numpy()
            if label == CORE and self.ablate:
                flip, ent = bayes_risk(mean, std, q[1])
                diag.update(
                    flip=flip.cpu().numpy(),
                    bayes_entropy=ent.cpu().numpy(),
                    posterior_sigma=(0.5 * profile[-1]).exp().mean().item(),
                    mean_route=mean.argmax(0).cpu().numpy(),
                    selected_beta=beta,
                )
                for b in BETAS:
                    choices[f"beta={b:g}"] = (mean - b * std).argmax(0).cpu().numpy()
            if label == STAND:
                a, b, f = gate_inputs(base, mean, std, q, beta, k, self.anchor)
                w = gate(f)
                choices[GATE] = torch.lerp(a, b, w).argmax(0).cpu().numpy()
                choices[ALPHA] = torch.lerp(a, b, alphas[k]).argmax(0).cpu().numpy()
                diag.update(weights=w.cpu().numpy(), alpha=alphas[k])
        return choices, diag


def bootstrap(hits, dom, groups):
    """Shared resamples yield paired intervals by subtracting their bootstrap replicates."""
    nmethod, npanel, _ = hits.shape
    two_way = npanel == 15
    n = 2000 if two_way else BOOTSTRAP_DRAWS
    rng = np.random.default_rng(7219 if two_way else BOOTSTRAP_SEED)
    if two_way:
        panel_weights = gpu(
            rng.multinomial(npanel, np.full(npanel, 1 / npanel), size=n).T / npanel
        )
    else:
        hits = hits.mean(1, keepdims=True)
    micro = np.zeros((nmethod, n))
    macro = np.zeros_like(micro)
    strata = np.unique(dom)
    for source in strata:
        use = dom == source
        cells = hits[:, :, use]
        _, idx = np.unique(groups[use], return_inverse=True)
        if not two_way:
            idx = np.arange(use.sum())
        ng = idx.max() + 1
        sizes = np.bincount(idx)
        totals = (
            cells
            if np.array_equal(idx, np.arange(len(idx)))
            else np.array(
                [[np.bincount(idx, weights=row) for row in matrix] for matrix in cells]
            )
        )
        if two_way:
            counts = rng.multinomial(ng, np.full(ng, 1 / ng), size=n)
        else:
            ix = rng.integers(ng, size=(n, ng))
            counts = np.stack([np.bincount(i, minlength=ng) for i in ix])
        w = gpu(counts).double()
        values = (
            gpu(np.ascontiguousarray(totals)).double() @ w.T / (w @ gpu(sizes).double())
        )
        avg = (values * panel_weights).sum(1) if two_way else values[:, 0]
        vals = avg.cpu().numpy()
        macro += vals / len(strata)
        micro += vals * use.mean()
    return macro, micro


class Tables:
    def __init__(self):
        self.rows = defaultdict(list)
        self.runs = defaultdict(list)
        self.weights = defaultdict(list)

    def panel(
        self, dataset, split, k, seed, panel_seed, dom, group, truth, routes, diag
    ):
        key = dataset, split, k
        self.runs[key].append((panel_seed, dom, group, truth, routes))
        if split != "confirmation":
            return
        w = diag["weights"]
        self.weights[key].append(w)
        self.rows["gate_weights_by_budget"].append(
            dict(
                dataset=dataset,
                split=split,
                k=k,
                seed=seed,
                scope="seed",
                mean=w.mean(),
                q25=np.quantile(w, 0.25),
                q75=np.quantile(w, 0.75),
                alpha=diag["alpha"],
            )
        )
        opts = dict(
            dataset=dataset,
            split=split,
            k=k,
            seed=seed,
            method=CORE,
            posterior_sigma=diag["posterior_sigma"],
            selected_beta=diag["selected_beta"],
        )
        rows = self.rows["uncertainty_calibration_v2"]
        rows.append(dict(**opts, kind="posterior"))
        for b in BETAS:
            correct = truth[routes[f"beta={b:g}"], np.arange(len(dom))]
            rows.append(
                dict(**opts, kind="beta_sweep", beta=b, accuracy=correct.mean())
            )
        if k not in (20, 60):
            return
        hit = truth[diag["mean_route"], np.arange(len(dom))]
        regret = truth.max(0) - hit
        for risk in ("flip", "bayes_entropy"):
            order = np.argsort(diag[risk], kind="stable")
            for i, part in enumerate(np.array_split(order, 3), 1):
                entry = dict(
                    **opts,
                    kind="tertile",
                    risk=risk,
                    tertile=i,
                    n=len(part),
                    mean_risk=diag[risk][part].mean(),
                )
                for name, values in (("answer_error", 1 - hit), ("regret", regret)):
                    count = int(values[part].sum())
                    ci = binomtest(count, len(part)).proportion_ci(method="wilson")
                    entry.update(
                        {
                            name: count / len(part),
                            name + "_low": ci.low,
                            name + "_high": ci.high,
                        }
                    )
                rows.append(entry)
            for cov in np.linspace(0.1, 1.0, 10):
                part = order[: max(1, round(len(order) * cov))]
                rows.append(
                    dict(
                        **opts,
                        kind="coverage",
                        risk=risk,
                        coverage=cov,
                        n=len(part),
                        accuracy=hit[part].mean(),
                        regret=regret[part].mean(),
                    )
                )

    def summarize(self):
        for (dataset, split, k), runs in self.runs.items():
            panels = np.array([r[0] for r in runs])
            _, dom, groups, truth, first = runs[0]
            assert np.isfinite(truth).all()
            panel_ids = np.unique(panels)
            names = [n for n in first if not n.startswith("beta=")]
            observed, summaries, shares = [], [], []
            for name in names:
                choice = np.stack([r[-1][name] for r in runs])
                hit = truth[choice, np.arange(len(dom))]
                observed.append(hit)
                summaries.append(
                    np.stack([hit[panels == i].mean(0, dtype=float) for i in panel_ids])
                )
                shares.append(
                    (
                        np.mean([np.bincount(c).max() / len(c) for c in choice]),
                        np.mean([len(np.unique(c)) for c in choice]),
                    )
                )
            hits = np.stack(summaries)
            macro = np.stack(
                [hits[:, :, dom == d].mean(-1) for d in np.unique(dom)]
            ).mean(0)
            micro = hits.mean(-1)
            draws = bootstrap(hits, dom, groups)
            cond = dict(
                dataset=dataset,
                split=split,
                k=k,
                questions=len(dom),
                panels=len(panel_ids),
            )
            for i, name in enumerate(names):
                bounds = np.quantile([d[i] for d in draws], [0.025, 0.975], axis=1)
                row = dict(
                    **cond,
                    method=name,
                    macro=macro[i].mean(),
                    micro=micro[i].mean(),
                    macro_low=bounds[0, 0],
                    macro_high=bounds[1, 0],
                    micro_low=bounds[0, 1],
                    micro_high=bounds[1, 1],
                    top_share=shares[i][0],
                    mean_models_used=shares[i][1],
                )
                if k == 200:
                    self.rows["summary_table_v2"].append(row)
                if split == "confirmation":
                    self.rows["budget_curve_v2"].append(row)
                    if name not in (EMB, KNOWN):
                        self.rows["ablation_table_v2"].append(row)
                if name not in MATCH:
                    continue
                refs = [CPU, EMB, KNOWN, MATCH[name]]
                if name == GATE:
                    refs.append(ALPHA)
                if name == CORE and "v2_no_mc" in names:
                    refs.extend(["v2_no_mc", "v2_no_cross"])
                for ref in refs:
                    j = names.index(ref)
                    bounds = np.quantile(
                        [d[i] - d[j] for d in draws], [0.025, 0.975], axis=1
                    )
                    diff = observed[i] - observed[j]
                    self.rows["paired_comparisons_v2"].append(
                        dict(
                            **cond,
                            method=name,
                            reference=ref,
                            macro_gain=(macro[i] - macro[j]).mean(),
                            micro_gain=(micro[i] - micro[j]).mean(),
                            macro_ci_low=bounds[0, 0],
                            macro_ci_high=bounds[1, 0],
                            micro_ci_low=bounds[0, 1],
                            micro_ci_high=bounds[1, 1],
                            wins=int((micro[i] > micro[j]).sum()),
                            rescues=(diff > 0).sum(1).mean(),
                            harms=(diff < 0).sum(1).mean(),
                        )
                    )
        for (dataset, split, k), values in self.weights.items():
            w = np.concatenate(values)
            self.rows["gate_weights_by_budget"].append(
                dict(
                    dataset=dataset,
                    split=split,
                    k=k,
                    scope="all",
                    mean=w.mean(),
                    q25=np.quantile(w, 0.25),
                    q75=np.quantile(w, 0.75),
                )
            )
        self.runs.clear()
        self.weights.clear()


def five_tasks(p, track, tables):
    d, s, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    assert np.array_equal(d.prompt_ids, p.ids)
    names, rosters = test_rosters(d, s, prepared, family)
    texts = panel_text(p.ids, ROOT / "data/raw")
    main = track == "main"
    panels = (
        {s: p.support(track, s) for s in SEEDS}
        if main
        else dict(zip(p.study["seeds"], p.study["panels"]))
    )
    stages = (
        ("confirmation", "previous_test")
        if main
        else ("novel", "active", "coverage", "confirmation")
    )
    parts = p.parts if main else p.study
    query = np.concatenate([parts[name] for name in stages])
    with torch.no_grad():
        frozen = Frozen(track, "five_tasks", p.x, p.ids, query, main)
    for roster, ids, labels in rosters:
        order = np.argsort(ids)
        mids, y = ids[order], labels[order]
        model_names = [names[i] for i in mids]
        complete = np.isfinite(y[:, query]).all(0)
        with np.load(CONF / "embedllm_known_ids.npz") as f:
            assert np.array_equal(
                f["model_ids"][np.searchsorted(f["model_ids"], mids)], mids
            )
            known = known_choices(f, d, mids, query, (11,))[0][0].copy()
        if not main:
            with np.load(CONF / "nominal-replication/original.npz") as f:
                unseen = ~np.isin(query, parts["confirmation"])
                known[unseen] = (
                    f["weight"][mids] @ d.embeddings[query[unseen]].T
                    + f["bias"][mids, None]
                ).argmax(0)
        for panel_seed, support in panels.items():
            p.check(support, query)
            for k in BUDGETS if main else (200,):
                panel = support[:k]
                observed = y[:, panel]
                assert np.isfinite(observed).all()
                cpu = legacy.cpu_scores(
                    texts, p.dom, model_names, observed, panel, query, int(panel_seed)
                )
                if main and k in (120, 200):
                    # v1 evaluated these two budgets from float32 CPU score matrices.
                    cpu = cpu.astype(np.float32)
                if main:
                    control = legacy.native(p.x[panel], observed, p.x[query])
                else:
                    with np.load(
                        CONF
                        / f"nominal-replication/equal-200/{roster}/native-interleaved_{panel_seed}.npz"
                    ) as f:
                        assert np.array_equal(
                            f["panel"], p.ids[panel]
                        ) and np.array_equal(f["queries"], p.ids[query])
                        assert np.array_equal(f["model_ids"], mids)
                        control = f["deterministic"]
                for seed in (panel_seed,) if main else SEEDS:
                    h = d.labels[np.ix_(s.train_models, panel)] if main else None
                    routes, diag = frozen.routes(
                        seed, panel, p.dom[panel], observed, cpu, h
                    )
                    routes.update({EMB: control, KNOWN: known})
                    for stage in stages:
                        ix = np.flatnonzero(complete & np.isin(query, parts[stage]))
                        selected_diag = {
                            n: v[ix] if isinstance(v, np.ndarray) else v
                            for n, v in diag.items()
                        }
                        tables.panel(
                            roster,
                            stage if main else "study_" + stage,
                            k,
                            seed,
                            panel_seed,
                            p.dom[query[ix]],
                            p.group[query[ix]],
                            y[:, query[ix]],
                            {n: v[ix] for n, v in routes.items()},
                            selected_diag,
                        )
        tables.summarize()
        print(track, roster, flush=True)


def release(p, tables):
    p.bank("release")
    with (
        np.load(RELEASE / "panels.npz") as f,
        np.load(RELEASE / "routes.npz") as saved,
        np.load(ARCHIVE) as raw,
    ):
        panels = {key: f[key] for key in ("coverage", "control")}
        qid, cut = saved["prompts"], int(saved["fresh_count"])
        bank = np.unique(np.concatenate([v.ravel() for v in panels.values()]))
        ids = np.r_[bank, qid]
        assert len(np.unique(ids)) == len(ids) and np.array_equal(
            raw["model_ids"], np.arange(112)
        )
        x, dom, groups = (
            raw[key][ids] for key in ("embeddings", "benchmark_ids", "group_ids")
        )
        assert set(groups[: len(bank)]).isdisjoint(groups[len(bank) :])
    hist = grades("train.csv", np.r_[bank, qid[:cut]])
    truth = np.column_stack((hist[:, len(bank) :], grades("test.csv", qid[cut:])))
    query = np.arange(len(bank), len(ids))
    texts = panel_text(ids, ROOT / "data/raw")
    model_df = pd.read_csv(ROOT / "data/raw/model_order.csv").sort_values("model_id")
    assert np.array_equal(model_df.model_id, np.arange(len(truth)))
    with torch.no_grad():
        frozen = Frozen("release", "release112", x, ids, query, False)
    known = []
    for path, expected in (
        (RELEASE / "original.npz", qid[:cut]),
        (BASE / "release112/original.npz", qid[cut:]),
    ):
        with np.load(path) as f:
            assert np.array_equal(f["prompt_ids"], expected)
            known.append(f["deterministic"].ravel())
    known = np.concatenate(known)
    for name, design in panels.items():
        for j, support in enumerate(design):
            panel_seed = 8800 + j
            panel = np.searchsorted(bank, support)
            assert np.array_equal(bank[panel], support)
            obs = hist[:, panel]
            cpu = legacy.cpu_scores(
                texts,
                dom,
                model_df.model_name.to_numpy(),
                obs,
                panel,
                query,
                panel_seed,
            )
            if name == "coverage":
                with np.load(
                    RELEASE / f"matched-native-interleaved/{panel_seed}.npz"
                ) as f:
                    assert np.array_equal(f["probe_ids"], support) and np.array_equal(
                        f["query"], qid
                    )
                    control = f["choices"][0]
            else:
                control = legacy.native(x[panel], obs, x[query])
            for seed in SEEDS:
                routes, diag = frozen.routes(seed, panel, None, obs, cpu)
                routes.update({EMB: control, KNOWN: known})
                for part, ix in (
                    ("official", np.arange(cut, len(qid))),
                    ("reserve", np.arange(cut)),
                ):
                    tables.panel(
                        "release_112",
                        name + "_" + part,
                        200,
                        seed,
                        panel_seed,
                        dom[query[ix]],
                        groups[query[ix]],
                        truth[:, ix],
                        {n: v[ix] for n, v in routes.items()},
                        diag,
                    )
        tables.summarize()
        print("release", name, flush=True)


def external(dataset, reader, tables):
    models, _, x, text, d, y, xx, qq, dd, truth, orders = reader()
    query = np.arange(len(x), len(x) + len(xx))
    all_x, dom, texts = np.vstack((x, xx)), np.r_[d, dd], np.r_[text, qq]
    with torch.no_grad():
        frozen = Frozen("main", dataset, all_x, np.arange(len(all_x)), query, False)
    known = legacy.native(x, y, xx)
    for seed, panel in orders.items():
        assert np.all(panel < len(x)) and len(np.unique(panel)) == 200
        obs = y[:, panel]
        cpu = legacy.cpu_scores(texts, dom, models, obs, panel, query, seed)
        routes, diag = frozen.routes(seed, panel, None, obs, cpu)
        routes.update({EMB: legacy.native(x[panel], obs, xx), KNOWN: known})
        tables.panel(
            dataset, "external", 200, seed, seed, dd, query, truth, routes, diag
        )
    tables.summarize()


@torch.no_grad()
def policy_trials(reader, agents, dom, difficulty, eligible, y, query, deck_seeds):
    """Batch arrivals of equal panel length. Policies see only revealed probe cells."""
    from pilot_routing_acquisition import expected_switch_value

    def decks():
        return [
            ProbeDeck(dom, difficulty, eligible, np.random.default_rng(s))
            for s in deck_seeds
        ]

    def observe(active, cards, pos, prev):
        pos_gpu = gpu(pos)
        observed = y[
            gpu(active)[:, None, None],
            torch.arange(y.size(1), device="cuda")[None, :, None],
            pos_gpu[:, None, :],
        ]
        buckets = gpu(np.stack([cards[i].bucket[s] for i, s in zip(active, pos)]))
        return reader.observe(pos_gpu, observed, buckets, prev)

    def choices(profile):
        return reader.score(profile, query)[0].argmax(1).cpu().numpy()

    n = len(deck_seeds)
    runs = {}
    for cost, agent in agents.items():
        cards = decks()
        active = np.arange(n)
        pos = np.stack([d.warm for d in cards])
        prev = None
        lengths = np.empty(n, int)
        routes = np.empty((n, query[0].shape[-2]), int)
        while len(active):
            state, profile, leaders, _ = observe(active, cards, pos, prev)
            actions = (
                agent(state, gpu(np.array([cards[i].valid() for i in active])))
                .argmax(1)
                .cpu()
                .numpy()
            )
            done = (actions == STOP) | (pos.shape[1] == 200)
            if done.any():
                lengths[active[done]] = pos.shape[1]
                routes[active[done]] = choices(tuple(v[done] for v in profile))
            active = active[~done]
            if len(active):
                draws = np.stack(
                    [cards[i].draw(a) for i, a in zip(active, actions[~done])]
                )
                pos = np.column_stack((pos[~done], draws))
                prev = leaders[~done]
        runs[cost, "DQN"] = lengths, routes
        yield (
            cost,
            np.stack([d.used for d in cards]),
            np.stack([np.bincount(d.bucket[d.warm], minlength=15) for d in cards]),
        )
    lengths = np.empty(n, int)
    evpi_routes = np.empty_like(routes)
    open_evpi = np.ones(n, bool)
    cards = decks()
    balanced = np.stack([d.balanced for d in cards])
    controls = {cost: np.empty_like(routes) for cost in agents}
    for k in range(10, 201, 5):
        need = {cost: runs[cost, "DQN"][0] == k for cost in agents}
        active = np.flatnonzero(
            open_evpi | np.any(list(need.values()), axis=0) | (k == 200)
        )
        if not len(active):
            continue
        _, profile, leaders, _ = observe(active, cards, balanced[active, :k], None)
        routes = choices(profile)
        for cost, mask in need.items():
            controls[cost][active[mask[active]]] = routes[mask[active]]
        if open_evpi[active].any():
            mean, std = reader.net.scores(profile, reader.ref)
            prob = (mean + reader.ref[1]).sigmoid().gather(1, leaders)
            sd = std.gather(1, leaders) * prob * (1 - prob)
            evpi = expected_switch_value(
                (prob[:, 0] - prob[:, 1]).cpu().numpy(),
                sd.square().sum(1).sqrt().cpu().numpy(),
            ).mean(1)
            done = open_evpi[active] & ((evpi <= 0.0003) | (k == 200))
            lengths[active[done]], evpi_routes[active[done]] = k, routes[done]
            open_evpi[active[done]] = False
        if k == 200:
            fixed = routes
    for cost in agents:
        runs[cost, "Balanced Random"] = runs[cost, "DQN"][0], controls[cost]
        runs[cost, "Fixed-200"] = np.full(n, 200), fixed
        runs[cost, "EVPI"] = lengths, evpi_routes
    yield runs


def rl_eval(p, tables):
    d, s, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    _, rosters = test_rosters(d, s, prepared, family)
    bank = p.bank("main")
    dom = p.dom[bank]
    hist = p.training_grades("main")
    for roster, ids, all_y in rosters:
        order = np.argsort(ids)
        ids, all_y = ids[order], all_y[order]
        test = p.parts["confirmation"]
        test = test[np.isfinite(all_y[:, test]).all(0)]
        domains = p.dom[test]
        for guard, mid in {"pool": None, **INCUMBENTS}.items():
            mode = "pool" if mid is None else "add_one"
            condition = dict(
                dataset=roster, mode=mode, incumbent=guard, incumbent_id=mid
            )
            results = defaultdict(list)
            if mid is None:
                by = all_y[:, bank][None]
                truth = all_y[:, test][None]
                diff = hist.mean(0)
            else:
                incumbent = int(np.flatnonzero(p.models["train"] == mid)[0])
                by = np.stack(
                    (
                        np.broadcast_to(hist[incumbent], (len(ids), len(bank))),
                        all_y[:, bank],
                    ),
                    axis=1,
                )
                guard_labels = d.labels[s.train_models[incumbent], test]
                truth = np.stack(
                    (
                        np.broadcast_to(guard_labels, (len(ids), len(test))),
                        all_y[:, test],
                    ),
                    axis=1,
                )
                diff = np.delete(hist, incumbent, axis=0).mean(0)
            for seed in SEEDS:
                net, cp = load_encoder("main", seed, CORE)
                ref = reference_bank(
                    dom, seed, np.flatnonzero(np.isin(bank, p.support("main", seed)))
                )
                available = np.setdiff1d(
                    np.flatnonzero(np.isfinite(all_y[:, bank]).all(0)), ref
                )
                frozen = PosteriorStateV2(
                    net, cp["beta"], gpu(p.x[bank]), gpu(dom), ref
                )
                with torch.no_grad():
                    q = net.questions(gpu(p.x[test]))
                agents = {}
                for cost in COSTS:
                    agent = DuelingDQN43().cuda()
                    ck = torch.load(
                        ART / f"rl/{mode}_{cost}_{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    agent.load_state_dict(ck["weights"])
                    agents[cost] = agent.eval()
                for item in policy_trials(
                    frozen,
                    agents,
                    dom,
                    diff,
                    available,
                    gpu(by),
                    q,
                    seed + 97 * ids[: len(by)],
                ):
                    if isinstance(item, dict):
                        runs = item
                    else:
                        cost, used, warm = item
                        # Deck buckets sort historical pass rate from lowest (hard) to highest (easy).
                        for b, count in enumerate(used.sum(0)):
                            tables.rows["rl_bucket_usage_v2"].append(
                                dict(
                                    **condition,
                                    seed=seed,
                                    cost=cost,
                                    bucket=b,
                                    domain=b // 3,
                                    difficulty=("Hard", "Medium", "Easy")[b % 3],
                                    selected=count,
                                    warmup=warm[:, b].sum(),
                                    selected_total=used.sum(),
                                    fraction=count / used.sum()
                                    if used.sum()
                                    else np.nan,
                                )
                            )
                for (cost, name), (num, route) in runs.items():
                    hit = np.take_along_axis(truth, route[:, None, :], axis=1)[:, 0]
                    results[cost, name].append((hit, num, route))
                    for j, row in enumerate(hit):
                        tables.rows["rl_probing_summary_v2"].append(
                            dict(
                                **condition,
                                kind="run",
                                method=name,
                                cost=cost,
                                seed=seed,
                                newcomer="pool" if mid is None else int(ids[j]),
                                mean_probes=num[j],
                                saved_fraction=1 - num[j] / 200,
                                micro=row.mean(),
                                macro=np.mean(
                                    [
                                        row[domains == v].mean()
                                        for v in np.unique(domains)
                                    ]
                                ),
                            )
                        )
            for cost in COSTS:
                methods = ("DQN", "Balanced Random", "EVPI", "Fixed-200")
                hits = np.stack(
                    [
                        [v[0].mean(0, dtype=float) for v in results[cost, name]]
                        for name in methods
                    ]
                )
                macro, micro = bootstrap(hits, domains, p.group[test])
                for i, name in enumerate(methods):
                    records = results[cost, name]
                    lengths = np.concatenate([v[1] for v in records])
                    row = dict(
                        **condition,
                        kind="summary",
                        method=name,
                        cost=cost,
                        mean_probes=lengths.mean(),
                        saved_fraction=1 - lengths.mean() / 200,
                        early_stop=(lengths < 200).mean(),
                        micro=hits[i].mean(),
                        macro=np.mean(
                            [
                                hits[i][:, domains == v].mean()
                                for v in np.unique(domains)
                            ]
                        ),
                        micro_low=np.quantile(micro[i], 0.025),
                        micro_high=np.quantile(micro[i], 0.975),
                        macro_low=np.quantile(macro[i], 0.025),
                        macro_high=np.quantile(macro[i], 0.975),
                    )
                    if i == 0:
                        for j, key in enumerate(("random", "evpi", "fixed"), 1):
                            gap = hits[0] - hits[j]
                            row.update(
                                {
                                    key + "_micro_gain": gap.mean(),
                                    key + "_micro_ci_low": np.quantile(
                                        micro[0] - micro[j], 0.025
                                    ),
                                    key + "_micro_ci_high": np.quantile(
                                        micro[0] - micro[j], 0.975
                                    ),
                                    key + "_macro_gain": np.mean(
                                        [
                                            gap[:, domains == v].mean()
                                            for v in np.unique(domains)
                                        ]
                                    ),
                                    key + "_macro_ci_low": np.quantile(
                                        macro[0] - macro[j], 0.025
                                    ),
                                    key + "_macro_ci_high": np.quantile(
                                        macro[0] - macro[j], 0.975
                                    ),
                                }
                            )
                    tables.rows["rl_probing_summary_v2"].append(row)
            print("RL evaluation", roster, guard, flush=True)


@torch.no_grad()
def efficiency(p, tables):
    import gc
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer
    from coldstart.distilled_text import BACKBONE, REVISION, batch_ids
    from train_residual_distilled import restore_student

    d, s, _, _, prepared, family = input_context(ROOT / "artifacts/main_v2")
    names, rosters = test_rosters(d, s, prepared, family)
    _, ids, labels = rosters[0]
    order = np.argsort(ids)
    panel, query = p.support("main", 11), p.parts["confirmation"]
    y = labels[np.ix_(order, panel)]
    dom, obs = gpu(p.dom[panel]), gpu(y)
    support, qq = np.split(
        panel_text(p.ids[np.r_[panel, query]], ROOT / "data/raw"), [len(panel)]
    )
    tokenizer = AutoTokenizer.from_pretrained(
        BACKBONE, revision=REVISION, local_files_only=True
    )

    def clock(call):
        torch.cuda.synchronize()
        start = perf_counter()
        result = call()
        torch.cuda.synchronize()
        return result, 1000 * (perf_counter() - start)

    rows = tables.rows["latency_vram_v2"]
    for name in (CORE, STAND, GATE):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        net, cp = load_encoder("main", 11, CORE if name == CORE else STAND)
        if name == CORE:
            encoder = SentenceTransformer(
                BACKBONE, revision=REVISION, device="cuda", local_files_only=True
            )
        else:
            encoder, _ = restore_student("main", 11)
        gate = load_gate("main", 11)[0] if name == GATE else None

        def features(text):
            if name == CORE:
                return encoder.encode(
                    list(text),
                    batch_size=64,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
            raw = tokenizer(
                list(text), add_special_tokens=False, truncation=False, verbose=False
            )["input_ids"]
            seq = [
                [
                    tokenizer.cls_token_id,
                    *(v if len(v) <= 254 else v[:101] + v[-153:]),
                    tokenizer.sep_token_id,
                ]
                for v in raw
            ]
            vec = torch.empty(len(seq), 800, device="cuda")
            order = np.argsort([len(v) for v in seq])
            for start in range(0, len(seq), 64):
                ix = order[start : start + 64]
                data = batch_ids(seq, ix, tokenizer.pad_token_id, "cuda")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pooled, skills, *_ = encoder(
                        data["input_ids"], data["attention_mask"].bool()
                    )
                vec[ix] = torch.cat((pooled, skills), -1).float()
            return vec

        def onboard():
            pool = None
            if gate is not None:
                pool, _ = fit_pool(
                    None,
                    p.dom[panel],
                    y,
                    support,
                    p.ids[panel],
                    [names[i] for i in ids[order]],
                    11,
                    text_only=True,
                )
            return pool, net.encode(features(support), dom, obs)

        (pool, profile), on_ms = clock(onboard)

        def score(text):
            q = net.questions(features(text))
            mean, std = net.scores(profile, q)
            if gate is None:
                return (mean - cp["beta"] * std).argmax(0)
            cpu = gpu(predict(pool, None, text)).float()
            a, b, f = gate_inputs(cpu, mean, std, q, cp["beta"], len(panel), True)
            return torch.lerp(a, b, gate(f)).argmax(0)

        score(qq[:16])
        for count in (16, len(qq)):
            _, ms = clock(lambda: score(qq[:count]))
            rows.append(
                dict(
                    kind="online",
                    dataset="audited_13",
                    method=name,
                    batch=count,
                    probes=len(panel),
                    onboard_ms_per_model=on_ms / len(ids),
                    infer_ms_per_query=ms / count,
                    peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
                    input="raw text; loaded weights",
                    memory_scope="PyTorch allocated",
                )
            )
        net = encoder = gate = pool = profile = None
    old = pd.read_csv(V1_REPORT / "latency_vram.csv")
    rows.extend(
        old[old.kind.isin(["online", "published"])]
        .assign(source="v1 published")
        .to_dict("records")
    )
    for path in sorted(ART.glob("*/*.pt")):
        cp = torch.load(path, map_location="cpu", weights_only=True)
        rows.append(
            dict(
                kind="training",
                method=f"{path.parent.name}/{path.stem}",
                **{
                    key: cp[key]
                    for key in (
                        "train_seconds",
                        "peak_vram_mib",
                        "beta",
                        "best_step",
                        "episodes",
                        "completed_steps",
                        "train_questions",
                        "dev_macro",
                        "dev_objective",
                    )
                    if key in cp
                },
            )
        )


def comparisons(frames):
    old_summary = pd.read_csv(V1_REPORT / "summary_table.csv")
    old_budget = pd.read_csv(V1_REPORT / "budget_curve.csv")
    pairs = frames["paired_comparisons_v2"]
    records = []

    def add(condition, metric, a, b, units="fraction", **extra):
        records.append(
            dict(
                **condition,
                metric=metric,
                v1=a,
                v2=b,
                change=b - a,
                unit=units,
                **extra,
            )
        )

    for split_table, prev, curr in (
        ("budget", old_budget, frames["budget_curve_v2"]),
        ("fixed", old_summary, frames["summary_table_v2"]),
    ):
        for row in curr[curr.method.isin([CORE, STAND, GATE, ALPHA])].itertuples():
            key = dict(
                dataset=row.dataset,
                split=row.split,
                k=row.k,
                method=row.method,
                reference=MATCH[row.method],
            )
            ref = prev[
                (prev.dataset == row.dataset)
                & (prev.split == row.split)
                & (prev.k == row.k)
                & (prev.method == MATCH[row.method])
            ]
            if ref.empty or (
                split_table == "fixed"
                and row.split == "confirmation"
                and row.method != ALPHA
            ):
                continue
            ref = ref.iloc[0]
            pair = pairs[
                np.logical_and.reduce([pairs[n] == v for n, v in key.items()])
            ].iloc[0]
            for metric in ("micro", "macro", "top_share"):
                extra = (
                    {}
                    if metric == "top_share"
                    else dict(
                        paired_gain=pair[metric + "_gain"],
                        ci_low=pair[metric + "_ci_low"],
                        ci_high=pair[metric + "_ci_high"],
                    )
                )
                add(key, metric, ref[metric], getattr(row, metric), **extra)
            old_cpu = prev[
                (prev.dataset == row.dataset)
                & (prev.split == row.split)
                & (prev.k == row.k)
                & (prev.method == CPU)
            ].iloc[0]
            new_cpu = curr[
                (curr.dataset == row.dataset)
                & (curr.split == row.split)
                & (curr.k == row.k)
                & (curr.method == CPU)
            ].iloc[0]
            add(
                key,
                "micro_gain_over_CPU",
                ref.micro - old_cpu.micro,
                row.micro - new_cpu.micro,
            )
    old_ablation = pd.read_csv(V1_REPORT / "ablation_table.csv")
    old_unc = old_ablation.query("kind=='uncertainty'")
    old_sweep = old_ablation[old_ablation.method.str.startswith("VSet beta=")].copy()
    old_sweep["beta"] = old_sweep.method.str.split("=").str[-1].astype(float)
    new_sweep = frames["uncertainty_calibration_v2"].query("kind=='beta_sweep'")
    common_beta = [0.0, 0.25, 0.5, 1.0]
    for (roster, k), block in new_sweep[new_sweep.beta.isin(common_beta)].groupby(
        ["dataset", "k"]
    ):
        prev = old_sweep[
            (old_sweep.dataset == roster)
            & (old_sweep.k == k)
            & old_sweep.beta.isin(common_beta)
        ].micro
        current = block.groupby("beta").accuracy.mean()
        add(
            dict(
                dataset=roster,
                split="confirmation",
                k=k,
                method=CORE,
                reference=OLD_CORE,
            ),
            "micro_range_common_beta_grid",
            prev.max() - prev.min(),
            current.max() - current.min(),
        )
    timing = frames["latency_vram_v2"].query("kind=='online'")
    for name in (CORE, STAND, GATE):
        for r in timing[timing.method == name].itertuples():
            prev = timing[
                (timing.method == MATCH[name]) & (timing.batch == r.batch)
            ].iloc[0]
            for col, unit in (
                ("infer_ms_per_query", "ms/query"),
                ("peak_vram_mib", "MiB"),
                ("onboard_ms_per_model", "ms/model"),
            ):
                add(
                    dict(
                        dataset="audited_13",
                        split="serving",
                        k=200,
                        batch=r.batch,
                        method=name,
                        reference=MATCH[name],
                    ),
                    col,
                    prev[col],
                    getattr(r, col),
                    unit,
                )
    cal = frames["uncertainty_calibration_v2"].query("kind=='tertile' and risk=='flip'")
    for (roster, k), block in cal.groupby(["dataset", "k"]):
        old = (
            old_unc[(old_unc.dataset == roster) & (old_unc.k == k)]
            .groupby("tertile")
            .micro.mean()
        )
        new = block.groupby("tertile").answer_error.mean()
        add(
            dict(
                dataset=roster,
                split="confirmation",
                k=k,
                method="mean flip risk",
                reference="v1 selected score SD",
            ),
            "high_minus_low_answer_error",
            old.loc[1] - old.loc[3],
            new.loc[3] - new.loc[1],
        )
    old_rl = pd.read_csv(V1_REPORT / "rl_probing_summary.csv").query(
        "kind=='run' and method=='DQN'"
    )
    rl = frames["rl_probing_summary_v2"].query("kind=='run' and method=='DQN'")
    for (roster, guard), block in rl.groupby(["dataset", "incumbent"]):
        old = old_rl[
            (old_rl.dataset == roster)
            & (old_rl["mode"] == ("pool" if guard == "pool" else "add_one"))
        ]
        key = dict(
            dataset=roster,
            split="confirmation",
            method="DQN",
            reference="v1 DQN",
            incumbent=guard,
        )
        for metric, old_value, new_value, unit in (
            (
                "early_stop_fraction",
                (old.mean_probes < 200).mean(),
                (block.mean_probes < 200).mean(),
                "fraction",
            ),
            (
                "mean_probes",
                old.mean_probes.mean(),
                block.mean_probes.mean(),
                "questions",
            ),
            ("micro", old.micro.mean(), block.micro.mean(), "fraction"),
        ):
            add(
                key,
                metric,
                old_value if guard != "q90" else np.nan,
                new_value,
                unit,
                note="Different cost grids; q90 has no v1 comparator",
            )
    return pd.DataFrame(records)


def write_report(frames):
    summary, pairs, delta, rl = (
        frames[n]
        for n in (
            "summary_table_v2",
            "paired_comparisons_v2",
            "v1_vs_v2_comparison",
            "rl_probing_summary_v2",
        )
    )

    def fmt(x):
        return f"{100 * x:.2f}"

    def gain(r):
        return f"{100 * r.micro_gain:+.2f} [{100 * r.micro_ci_low:+.2f}, {100 * r.micro_ci_high:+.2f}]"

    findings = []
    for roster in ("audited_13", "expanded_37"):
        low = pairs[
            (pairs.dataset == roster)
            & (pairs.split == "confirmation")
            & pairs.k.isin([40, 60, 100, 120])
            & (pairs.method == GATE)
        ]
        against = low[low.reference == OLD_GATE]
        fixed = low[low.reference == ALPHA]
        findings.append(
            f"- {roster} 在 40、60、100、120 題時，學習式閘門相對 v1 閘門的四個 micro 差異平均 {100 * against.micro_gain.mean():+.2f} pp，{(against.micro_ci_low > 0).sum()}/4 個區間完全高於零。相對逐預算固定權重為 {(fixed.micro_ci_low > 0).sum()} 勝、{(fixed.micro_ci_high < 0).sum()} 負，其餘區間含零。"
        )
    full = summary.query("dataset=='expanded_37' and split=='confirmation'").set_index(
        "method"
    )
    full_pair = pairs.query(
        "dataset=='expanded_37' and split=='confirmation' and k==200 and method==@STAND"
    ).set_index("reference")
    findings.append(
        f"- 37 模型池考滿 200 題時，純 LoRA 最常被選模型的流量占比由 {fmt(full.loc[OLD_STAND, 'top_share'])}% 變為 {fmt(full.loc[STAND, 'top_share'])}%。準確率相對 v1 為 {gain(full_pair.loc[OLD_STAND])} pp，相對 CPU 為 {gain(full_pair.loc[CPU])} pp。這組比較同時改變輸入、表示法和損失，無法單獨歸因於跨模型注意力。"
    )
    for method in (STAND, GATE):
        rb = pairs[
            (pairs.dataset == "release_112")
            & (pairs.method == method)
            & (pairs.reference == CPU)
        ]
        findings.append(
            f"- release_112 的 {method} 在四個切分相對 CPU 的 micro 增益介於 {100 * rb.micro_gain.min():+.2f} 與 {100 * rb.micro_gain.max():+.2f} pp。{(rb.micro_ci_low > 0).sum()} 個區間完全高於零，{(rb.micro_ci_high < 0).sum()} 個完全低於零。"
        )
    for roster in ("audited_13", "expanded_37"):
        effect = pairs.query(
            "dataset==@roster and split=='confirmation' and k==200 and method==@CORE"
        ).set_index("reference")
        findings.append(
            f"- {roster} 滿預算的 MPNet 加入跨模型注意力，與移除該層版本的差異為 {gain(effect.loc['v2_no_cross'])} pp。使用八次抽樣與單次抽樣的差異為 {gain(effect.loc['v2_no_mc'])} pp。"
        )
    transfer = pairs[(pairs.method == STAND) & (pairs.reference == OLD_STAND)]
    release_gain = 100 * transfer[transfer.dataset == "release_112"].micro_gain
    findings.append(
        f"- release_112 的純 LoRA 四個切分相對 v1 提升 {release_gain.min():.2f}～{release_gain.max():.2f} pp。閘門訓練時最多看到 30 個候選，挑參數時固定為 13 個。部署到 112 個候選時，CPU 優勢變大，這是閘門退步的一個可能原因。目前沒有單獨控制池規模的消融。"
    )
    outside = transfer[transfer.split == "external"].set_index("dataset")
    findings.append(
        f"- 使用凍結主線網路並關閉五任務錨點時，純 LoRA 相對 v1 在 LLMRouterBench 為 {gain(outside.loc['LLMRouterBench'])} pp，在 xRouteBench 為 {gain(outside.loc['xRouteBench'])} pp。兩項外部基準都觀察到退步。"
    )

    lines = [
        "# 冷啟動路由 v2 實驗報告",
        "",
        "準確率以 % 表示，差異與 95% 信賴區間以百分點（pp）表示。micro 是所有題目的平均，macro 是先算各領域準確率再等權平均。下表中的差異均使用相同模型、題目和探題面板逐題配對。",
        "",
        "## 主要發現",
        "",
        *findings,
        "",
        "## 四個改動各自檢驗什麼",
        "",
        "1. v1 的閘門只在 200 題學習，輸入也看不到題數與候選數。v2 在六種預算收集完整分數，用 13 個輸入逐題決定 CPU 和 DL 的混合權重。逐預算固定權重可檢驗逐題調整是否真的多帶來準確率。",
        "2. v1 的題目向量長度也會改變分數標準差。v2 把向量正規化為單位長度，以八次抽樣的邊際答對機率訓練，再用翻轉機率和預測熵排列風險。風險高低是否有意義，由各組的實際錯選率判斷。",
        "3. v1 分別編碼每個候選，在新領域使用固定歷史統計，LoRA 只提供 32 維技能。v2 讀取完整的 800 維，按當次面板比較模型，在每題扣除其他模型答對率、再扣除自身平均差異，最後讓候選以一層注意力交換資訊。流量占比用來檢驗分流是否變廣。",
        "4. v1 的每步獎勵取決於哪個模型排名第一，微小的分數變化就可能改變獎勵。v2 以平滑選擇機率計算期望準確率，把變動量乘以 0.25，另掃描四種成本，並讓策略看到翻轉風險的平均值和最大值。省題與準確率分別量測。",
        "",
        "## 低預算融合",
        "",
        "| 模型池 | 探題數 | v1 閘門 | v2 閘門 | v2 − v1 [95% CI] | v2 − CPU [95% CI] | DL 平均權重 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    weights = (
        frames["gate_weights_by_budget"]
        .query("scope=='all'")
        .set_index(["dataset", "k"])
    )
    for r in delta.query(
        "metric=='micro' and method==@GATE and split=='confirmation'"
    ).itertuples():
        pick = pairs[
            (pairs.dataset == r.dataset)
            & (pairs.split == r.split)
            & (pairs.k == r.k)
            & (pairs.method == GATE)
        ].set_index("reference")
        lines.append(
            f"| {r.dataset} | {r.k:.0f} | {fmt(r.v1)} | {fmt(r.v2)} | {gain(pick.loc[OLD_GATE])} | {gain(pick.loc[CPU])} | {weights.loc[(r.dataset, r.k), 'mean']:.3f} |"
        )
    lines.append("")
    for roster in ("audited_13", "expanded_37"):
        w = weights.loc[roster, "mean"].sort_index()
        lines.append(
            f"- {roster} 的平均 DL 權重由 20 題的 {w.loc[20]:.3f} 變成 200 題的 {w.loc[200]:.3f}，全程最高點在 {w.idxmax()} 題。六個預算{'呈單調下降' if w.is_monotonic_decreasing else '並未單調下降'}。"
        )
    lines += [
        "",
        "## 固定 200 題的部署結果",
        "",
        "| 模型池 | 題組 | CPU | v1 純 LoRA | v2 純 LoRA | v2 固定權重 | v2 閘門 | 閘門 − CPU [95% CI] | 閘門 − v1 閘門 [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (roster, split), block in summary.groupby(["dataset", "split"], sort=False):
        b = block.set_index("method").micro
        pair = pairs[
            (pairs.dataset == roster)
            & (pairs.split == split)
            & (pairs.k == 200)
            & (pairs.method == GATE)
        ].set_index("reference")
        lines.append(
            f"| {roster} | {split} | {fmt(b[CPU])} | {fmt(b[OLD_STAND])} | {fmt(b[STAND])} | {fmt(b[ALPHA])} | {fmt(b[GATE])} | {gain(pair.loc[CPU])} | {gain(pair.loc[OLD_GATE])} |"
        )
    lines += [
        "",
        "## 流量集中、消融與風險校準",
        "",
        "| 模型池 | 方法 | micro | 最常被選的模型所占流量 | 平均有收到題目的模型數 |",
        "|---|---|---:|---:|---:|",
    ]
    for r in frames["ablation_table_v2"].query("k==200").itertuples():
        lines.append(
            f"| {r.dataset} | {r.method} | {fmt(r.micro)} | {fmt(r.top_share)} | {r.mean_models_used:.1f} |"
        )
    lines += [
        "",
        "翻轉風險估計第一名與第二名交換名次的機率。MacKay 熵衡量第一名答對與答錯的不確定程度。兩者都按後驗平均分數選出的第一名評估。下表列出三個種子平均的實際答錯率與可避免錯選率，後者只計入同池有其他模型答對的題目。低風險保留 30% 的準確率可與全覆蓋準確率直接比較。各種子的 Wilson 95% 區間、十個覆蓋率與完整 β 掃描見 uncertainty_calibration_v2.csv。",
        "",
        "| 模型池 | k | 風險 | 答錯率（低／中／高） | 可避免錯選率（低／中／高） | 30%／100% 覆蓋準確率 | 錯選率依序上升 |",
        "|---|---:|---|---|---|---|---|",
    ]
    cal = frames["uncertainty_calibration_v2"]
    for (roster, k, risk), block in cal.query("kind=='tertile'").groupby(
        ["dataset", "k", "risk"]
    ):
        val = block.groupby("tertile")[["answer_error", "regret"]].mean()
        cov = (
            cal[
                (cal.kind == "coverage")
                & (cal.dataset == roster)
                & (cal.k == k)
                & (cal.risk == risk)
            ]
            .groupby("coverage")
            .accuracy.mean()
        )
        lines.append(
            f"| {roster} | {k} | {risk} | {' / '.join(map(fmt, val.answer_error))} | {' / '.join(map(fmt, val.regret))} | {fmt(cov.iloc[2])} / {fmt(cov.iloc[-1])} | {'是' if val.regret.is_monotonic_increasing else '否'} |"
        )
    lines.append("")
    for roster in ("audited_13", "expanded_37"):
        sigma = (
            cal.query("kind=='posterior' and dataset==@roster")
            .groupby("k")
            .posterior_sigma.mean()
        )
        sweep = delta.query(
            "dataset==@roster and metric=='micro_range_common_beta_grid' and k==20"
        ).iloc[0]
        lines.append(
            f"- {roster} 的平均潛在標準差從 20 題的 {sigma[20]:.3f} 變為 200 題的 {sigma[200]:.3f}。在兩版都有測量的 β = 0、0.25、0.5、1 上，20 題時的最高與最低 micro 差距由 {fmt(sweep.v1)} pp 變為 {fmt(sweep.v2)} pp。"
        )
    lines += [
        "",
        "## 主動選題與停考",
        "",
        "| 模型池 | 守門員或模式 | 每批成本 | 平均題數 | 提早停考 % | micro | 對同題數隨機 [95% CI] | 對固定 200 題 [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rl.query("kind=='summary' and method=='DQN'").itertuples():

        def diff(prefix):
            return f"{100 * getattr(r, prefix + '_micro_gain'):+.2f} [{100 * getattr(r, prefix + '_micro_ci_low'):+.2f}, {100 * getattr(r, prefix + '_micro_ci_high'):+.2f}]"

        lines.append(
            f"| {r.dataset} | {r.incumbent} | {r.cost:g} | {r.mean_probes:.1f} | {fmt(r.early_stop)} | {fmt(r.micro)} | {diff('random')} | {diff('fixed')} |"
        )
    lines += [
        "",
        "v1 的 q100 在 450 次部署中有 57 次提早停止。以下以各版各自的成本組合合併描述，兩版成本不同，無法用這個差異單獨估計平滑獎勵的效果。",
        "",
    ]
    for guard, block in rl.query(
        "kind=='run' and method=='DQN' and mode=='add_one'"
    ).groupby("incumbent"):
        lines.append(
            f"- {guard} 有 {(block.mean_probes < 200).sum()} / {len(block)} 次提早停止，其中 {(block.mean_probes == 10).sum()} 次只考 10 題暖機題。"
        )
    usage = frames["rl_bucket_usage_v2"].groupby("difficulty").selected.sum()
    lines += [
        "",
        "排除暖機、合計所有部署後，DQN 選擇的各難度探題占比為 "
        + "、".join(f"{i} {fmt(v / usage.sum())}%" for i, v in usage.items())
        + "。題桶依歷史模型答對率三等分。難度本身無法直接證明題目能區別候選模型。",
        "",
        "## 推論效率",
        "",
        "| 方法 | 批次 | 每題 ms | 加入模型 ms／模型 | 峰值 MiB |",
        "|---|---:|---:|---:|---:|",
    ]
    latency = frames["latency_vram_v2"]
    first_fit = latency[latency.method == "main/v2_mpnet_11"].train_seconds.iloc[0]
    first_start = (ART / "main/v2_mpnet_11.pt").stat().st_mtime - first_fit
    elapsed = ((ART / "evaluation_latency.joblib").stat().st_mtime - first_start) / 60
    for r in latency[
        (latency.kind == "online")
        & latency.method.isin([CPU, OLD_STAND, CORE, STAND, GATE])
    ].itertuples():
        lines.append(
            f"| {r.method} | {r.batch:.0f} | {r.infer_ms_per_query:.3f} | {r.onboard_ms_per_model:.2f} | {r.peak_vram_mib:.0f} |"
        )
    lines += [
        "",
        "v2 用原始文字實測，包含斷詞、GPU 編碼與路由。Hybrid 另含 CPU 文字核。已載入模型，計時前後同步 CUDA，峰值採 PyTorch 配置量。v1 與重裝備點引用既有量測，重裝備是 48 題冷批次與整卡顯存。這些單次延遲不含統計區間。",
        "",
        "## 資料邊界與統計方法",
        "",
        "沿用 Protocol 的 62 個訓練、13 個驗證、13 個稽核測試模型與 24 個擴展模型。三條軌道分別有 10,748／4,376／7,469 道訓練題。release 的 development 也排除 release_held，剩 3,109 題，其餘軌道有 3,372 題。LoRA 快取的題號或位置逐一核對後才串接 768 和 32 維，標準化參數只從各自訓練題估計。原生五任務使用領域錨點，112 模型及兩個外部池一律傳入 domain_ids=None。112 模型與歷史模型身分有重疊，此處評估的是題組隔離下的面板冷啟動。",
        "",
        "24 個編碼器各 4,500 步。v2_no_cross 與 v2_no_mc 都使用 768 維 MPNet，以 v2_mpnet 為單一元件對照。前者移除跨模型注意力，後者只抽一次。每個 checkpoint 都先檢查兩種置換與梯度。β 和編碼器按六預算平均驗證 macro 挑選。九個閘門各訓練 600 步，訓練包含完整驗證池、四個 6 模型子池及三個 30 模型訓練子池。最佳 checkpoint 與各預算固定權重都只看完整 13 模型 development 的 0.65 macro + 0.35 micro。這份 development 同時參與閘門訓練與選型，獨立測試才用於報告其泛化。",
        "",
        "每個 RL 模式、成本及種子訓練 2,000 回合，共 48,000 回合。add_one 訓練沿用 q100（Meta-Llama-3-70B-Instruct，ID 50），評估時也測 q90（SUSTech-SUS-Chat-34B，ID 83）。每次出 5 題，10 題暖機，200 題上限。Balanced Random 與 DQN 逐次配對相同題數，EVPI 及 Fixed-200 共用相同暖機和題庫。測試真值只用於計分，策略觀察不含參考題正解。",
        "",
        f"主線與外部固定三個種子後依領域成對抽題 {BOOTSTRAP_DRAWS:,} 次。study 與 release 的每份面板先平均三個網路種子，再同時重抽 15 份面板與領域內題組 2,000 次。救回及換錯按每次部署計算，勝場按每份面板的 micro 增益計算。所有 95% 區間均為逐項區間，未校正多重比較。風險三分位的 Wilson 區間按單一種子列出，同一道題在不同種子重複出現。選擇性曲線按每種風險由低到高取題。",
        "",
        "CPU-18D 是沿用的名稱，實際向量維度等於領域數加八。主線與外部同預算 EmbedLLM 使用原版 TextMF 訓練 50 epochs，study 與 release coverage 沿用已核對的面板內選 epoch 對照。known 以完整參考資料建模。v1 指標來自既有 CSV，同場的逐題 v1 決策則從凍結權重重算。逐項對照檔內的 change 是兩份表的差值，paired_gain 與 CI 則使用同場配對決策。",
        "",
        f"權重檔記錄的擬合時間累計 {latency.train_seconds.sum() / 60:.1f} 分鐘，七個評估階段累計 {latency.evaluation_seconds.sum() / 60:.1f} 分鐘。閘門、RL 與獨立評估有行程並行，因此累計時間有重疊。原始文字延遲在其他工作全部結束後單獨測量。",
        "",
        f"依第一個編碼器的擬合秒數與完成時間推算，從開始擬合到完成延遲評估約 {elapsed:.1f} 分鐘，已超過規格預估的 30 分鐘上限。此跨度尚未包含最後的繪圖。",
        "",
        "## 新增檔案",
        "",
        "- 函式庫位於 `src/coldstart/dl_router/`，共 `v2_encoder.py`、`v2_gate.py`、`v2_rl_prober.py` 三檔。",
        "- 五支腳本位於 `scripts/dl_experiments_v2/`，檔名與順序列於下方重現指令。",
        "- `artifacts/dl_extensions_v2/{main,study,release}/` 分別存放 `v2_mpnet_{seed}.pt`、`v2_lora_{seed}.pt`、`gate_{seed}.pt`。main 另含 `v2_no_cross_{seed}.pt` 與 `v2_no_mc_{seed}.pt`。每種都有 11、23、37 三個種子。",
        "- `artifacts/dl_extensions_v2/rl/{mode}_{cost}_{seed}.pt` 涵蓋 pool、add_one、四個成本與三個種子。七份 `evaluation_{stage}.joblib` 快取的 stage 為 main、study、release、llmrouterbench、xroutebench、rl、latency。",
        "- 本報告所在目錄的表格包括 "
        + "、".join(f"[`{name}.csv`]({name}.csv)" for name in sorted(frames))
        + "。",
        "- 四張 300 DPI 海報圖依序為 [探題預算與閘門](fig1_budget_curve_v2.png)、[準確率與延遲](fig2_accuracy_latency_pareto_v2.png)、[消融與不確定度](fig3_uncertainty_and_ablation_v2.png)、[主動選題](fig4_rl_probing_efficiency_v2.png)。",
        "",
        "## 重現指令",
        "",
        "```powershell",
        "$py = '.\\tmp\\routing-text-env\\Scripts\\python.exe'",
        "& $py -B scripts/dl_experiments_v2/train_v2_encoder.py --seeds 11 23 37 --device cuda",
        "& $py -B scripts/dl_experiments_v2/train_v2_gate.py --seeds 11 23 37 --device cuda",
        "& $py -B scripts/dl_experiments_v2/train_v2_rl.py --seeds 11 23 37 --costs 0.001 0.004 0.012 0.03 --device cuda",
        "& $py -B scripts/dl_experiments_v2/evaluate_v2.py --device cuda",
        "& $py -B scripts/dl_experiments_v2/plot_v2_figures.py",
        "```",
        "",
        "本次執行期間另以兩個 CUDA 行程分擔 RL 工作，主行程遇到已完成的權重即跳過。上方完整命令已涵蓋全部 24 個策略。分工時實際使用的參數如下。",
        "",
        "```powershell",
        "& $py -B scripts/dl_experiments_v2/train_v2_rl.py --seeds 37 --costs 0.001 0.004 0.012 0.03 --device cuda",
        "& $py -B scripts/dl_experiments_v2/train_v2_rl.py --seeds 23 --costs 0.012 0.03 --device cuda",
        "```",
    ]
    (REPORT / "DL_EXTENSIONS_V2_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def evaluate_stage(name, device):
    path = ART / f"evaluation_{name}.joblib"
    if path.is_file():
        return
    setup(device)
    p = Protocol()
    stages = dict(
        main=lambda t: five_tasks(p, "main", t),
        study=lambda t: five_tasks(p, "study", t),
        release=lambda t: release(p, t),
        llmrouterbench=lambda t: external("LLMRouterBench", llmrouterbench, t),
        xroutebench=lambda t: external("xRouteBench", xroutebench, t),
        rl=lambda t: rl_eval(p, t),
        latency=lambda t: efficiency(p, t),
    )
    tables = Tables()
    t = perf_counter()
    with threadpool_limits(limits=2):
        stages[name](tables)
    tables.rows["latency_vram_v2"].append(
        dict(kind="evaluation", method=name, evaluation_seconds=perf_counter() - t)
    )
    joblib.dump(dict(tables.rows), path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    print("completed", name, flush=True)


def run(device):
    REPORT.mkdir(parents=True, exist_ok=True)
    stages = ("main", "study", "release", "llmrouterbench", "xroutebench", "rl")
    pending = [
        name for name in stages if not (ART / f"evaluation_{name}.joblib").is_file()
    ]
    if pending:
        with ProcessPoolExecutor(max_workers=2) as workers:
            jobs = [workers.submit(evaluate_stage, name, device) for name in pending]
            for job in jobs:
                job.result()
    # Measure online latency alone after all other CPU and GPU work has finished.
    evaluate_stage("latency", device)
    records = defaultdict(list)
    for name in (*stages, "latency"):
        path = ART / f"evaluation_{name}.joblib"
        for table, rows in joblib.load(path).items():
            records[table].extend(rows)
    frames = {name: pd.DataFrame(rows) for name, rows in records.items()}
    frames["v1_vs_v2_comparison"] = comparisons(frames)
    for name, frame in frames.items():
        frame.to_csv(REPORT / f"{name}.csv", index=False)
    write_report(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    setup(args.device)
    run(args.device)
