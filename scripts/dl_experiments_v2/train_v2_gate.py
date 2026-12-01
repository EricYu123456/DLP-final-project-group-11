"""Learn fusion on development cells, with selection restricted to the full validation roster."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from train_v2_encoder import BUDGETS, Protocol, SEEDS, setup
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from coldstart.dl_router.data_bridge import ROOT, strict_cells
from coldstart.dl_router.v2_encoder import (
    ART,
    gpu,
    list_loss,
    load_encoder,
    training_features,
)
from coldstart.dl_router.v2_gate import ALPHAS, BudgetAwareGateMLP, gate_inputs
from fit_roster_panel import fit_pool
from panel_capabilities import panel_text, template_membership
from panel_text_kernel import kernel


@torch.no_grad()
def collect(p, track, seed, texts, names):
    dev, panel = p.development(track), p.support(track, seed)
    p.check(panel, dev)
    assert np.isin(panel, p.bank(track)).all()
    rng = np.random.default_rng(seed)
    val, train = p.models["val"], p.models["train"]
    rosters = [val] + [np.sort(rng.choice(val, 6, replace=False)) for _ in range(4)]
    rosters += [np.sort(rng.choice(train, 30, replace=False)) for _ in range(3)]
    models = np.unique(np.concatenate(rosters))
    y = strict_cells(models, p.ids[np.r_[panel, dev]])
    net, cp = load_encoder(track, seed, "v2_lora")
    x = training_features(p, track, seed)
    query = net.questions(x[dev])
    examples, selection = [], {}
    for k in BUDGETS:
        s = panel[:k]
        d = None if track == "release" else gpu(p.dom[s])
        for j, roster in enumerate(rosters):
            rows = np.searchsorted(models, roster)
            obs = y[rows, :k]
            pool, _ = fit_pool(
                None,
                p.dom[s],
                obs,
                texts[s],
                p.ids[s],
                names.loc[roster].to_numpy(),
                seed,
                text_only=True,
            )
            skill = pool["skill"]
            # Text kernels are identical across candidate subsets on the same panel.
            if j == 0:
                member = template_membership(texts[s], texts[dev], p.dom[s])
                cross = kernel(skill["text_kernel"], texts[dev], member)
            scores = (
                skill["z"] @ member.T + skill["axes"] @ (cross @ skill["weights"]).T
            )
            mean, std = net.scores(net.encode(x[s], d, gpu(obs)), query)
            base, dl, signals = gate_inputs(
                gpu(scores).float(), mean, std, query, cp["beta"], k, d is not None
            )
            item = (base, dl, signals, gpu(y[rows, len(panel) :]).float())
            examples.append(item)
            if j == 0:
                assert np.array_equal(roster, val) and len(roster) == 13
                selection[k] = item
    return examples, selection, gpu(p.dom[dev])


def objective(score, truth, weights):
    return (truth.gather(0, score.argmax(0, keepdim=True))[0] * weights).sum()


def fit(p, track, seed, texts, names):
    path = ART / track / f"gate_{seed}.pt"
    if path.is_file():
        assert (
            torch.load(path, weights_only=True, map_location="cpu")["completed_steps"]
            == 600
        )
        return
    start = perf_counter()
    examples, validation, dom = collect(p, track, seed, texts, names)
    weights = 0.65 / (dom.bincount()[dom] * 5) + 0.35 / len(dom)
    alpha = {}
    for k, (a, b, _, y) in validation.items():
        values = torch.stack(
            [objective(torch.lerp(a, b, w), y, weights) for w in ALPHAS]
        )
        alpha[k] = ALPHAS[int(values.argmax())]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = BudgetAwareGateMLP().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    best = -1.0
    for step in range(1, 601):
        net.train()
        a, b, f, y = examples[rng.integers(len(examples))]
        ix = torch.randint(len(f), (256,), device="cuda")
        score = torch.lerp(a[:, ix], b[:, ix], net(f[ix]))
        loss = list_loss(score / 0.5, y[:, ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0:
            net.eval()
            with torch.no_grad():
                quality = (
                    torch.stack(
                        [
                            objective(torch.lerp(a, b, net(f)), y, weights)
                            for a, b, f, y in validation.values()
                        ]
                    )
                    .mean()
                    .item()
                )
            if quality > best:
                best = quality
                cp = dict(
                    weights={
                        k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                    },
                    best_step=step,
                    dev_objective=quality,
                )
    cp.update(
        completed_steps=600,
        per_budget_alpha=alpha,
        train_seconds=perf_counter() - start,
        validation_models=p.models["val"].tolist(),
        validation_questions=len(dom),
    )
    torch.save(cp, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    print(
        track,
        seed,
        "gate",
        round(best, 5),
        alpha,
        round(cp["train_seconds"], 1),
        flush=True,
    )


def fit_seed(seed, device):
    setup(device)
    protocol = Protocol()
    texts = panel_text(protocol.ids, ROOT / "data/raw")
    names = (
        pd.read_csv(ROOT / "data/raw/model_order.csv").set_index("model_id").model_name
    )
    with threadpool_limits(limits=2):
        for track in ("main", "study", "release"):
            fit(protocol, track, seed, texts, names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    # Panel kernel fits are CPU-bound. Separate seed processes also isolate the CUDA RNGs.
    with ProcessPoolExecutor(max_workers=min(3, len(args.seeds))) as workers:
        jobs = [workers.submit(fit_seed, seed, args.device) for seed in args.seeds]
        for job in jobs:
            job.result()
