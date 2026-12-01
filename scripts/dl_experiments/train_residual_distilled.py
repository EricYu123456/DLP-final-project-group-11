"""Distill six cached teachers into text, fit joint VSet and calibrate the residual."""

import argparse
import math
import os
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
from train_vset_encoder import Episodes, Protocol, SEEDS, load_vset, setup, train
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from coldstart.conditional_text import consensus_features
from coldstart.distilled_text import batch_ids, tokenize
from coldstart.dl_router.data_bridge import CONF, OUT, ROOT, balanced_accuracy, npy_cells
from coldstart.dl_router.distilled_residual import (
    ConfidenceGateMLP,
    DistilledResidualRouter,
    distillation_loss,
    encode_text,
    zscore,
)
from coldstart.dl_router.set_encoder import history_stats, pair_rank
from coldstart.latent_answers import answer_arrays, tensors
from coldstart.nominal_response import train_reference
from fit_roster_panel import fit_pool, predict
from panel_capabilities import panel_text
from train_conditional_router import proxy_data
from train_nominal_router import load_net

PROXIES = ("qwen", "math", "yi", "phi", "moe-gated", "bagel-gated")


def teacher(protocol, track, history):
    positions = protocol.bank(track)
    ids = protocol.ids[positions]
    dom = protocol.dom[positions]
    evidence = proxy_data(CONF, ids, PROXIES, "development")
    aux = torch.as_tensor(consensus_features(evidence), device="cuda")
    aux = (aux - aux.mean(0)) / aux.std(0).clamp_min(0.01)
    _, _, axes = torch.linalg.svd(aux, full_matrices=False)
    aux = aux @ axes[:24].T
    raw = answer_arrays(evidence)
    folder = CONF / "nominal-large"
    if track == "main":
        net = load_net(folder / "dev.pt")
        with np.load(folder / "dev.npz") as f:
            historical = f["history"]
    else:
        # The main teacher has seen excluded groups. Refit the light NominalResponse
        # head on this bank only, using the same cached proxy measurements.
        with np.load(folder / "keys.npz") as f:
            lookup = {int(pid): i for i, pid in enumerate(f["prompt_ids"])}
        keys = npy_cells(folder / "keys.npz", "keys", [0], [lookup[i] for i in ids])[0]
        net, historical = train_reference(raw, dom, keys, history, 850, device="cuda")
    assert len(historical) == 62
    net.cuda().eval()
    z = torch.tensor(historical, device="cuda")
    probabilities = []
    with torch.no_grad():
        for i in range(0, len(dom), 256):
            sl = slice(i, i + 256)
            ds = torch.tensor(dom[sl], device="cuda")
            questions = net.query(tensors({k: v[sl] for k, v in raw.items()}, "cuda"), ds)
            probabilities.append(net.correctness(z, questions, ds)[0])
    return (torch.cat(probabilities).clamp(0.001, 0.999).logit() / 2).softmax(1), aux


class CachedLayers:
    """Cache deterministic frozen layers once. Batch by length to avoid padding work."""

    @torch.no_grad()
    def __init__(self, net, rows, pad, frozen):
        net.eval()
        self.lengths = np.asarray([len(r) for r in rows])
        offsets = np.r_[0, self.lengths.cumsum()]
        self.cache = torch.empty((int(offsets[-1]), 768), dtype=torch.bfloat16)
        self.offsets = torch.tensor(offsets[:-1])
        order = self.lengths.argsort()
        for j in range(0, len(rows), 64):
            ix = order[j : j + 64]
            data = batch_ids(rows, ix, pad, "cuda")
            mask = data["attention_mask"].bool()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hidden = net.prefix(data["input_ids"], mask)
                if frozen:
                    hidden = net.suffix(hidden, mask)
            cpu = hidden.to(device="cpu", dtype=torch.bfloat16)
            for v, idx in zip(cpu, ix):
                self.cache[offsets[idx] : offsets[idx + 1]] = v[: self.lengths[idx]]

    def batch(self, ix):
        length = torch.as_tensor(self.lengths[ix])
        col = torch.arange((int(length.max()) + 7) // 8 * 8)
        mask = col < length[:, None]
        address = self.offsets[ix, None] + torch.minimum(col, length[:, None] - 1)
        return self.cache[address].cuda(), mask.cuda()


def fit_student(net, cached, y, dom, soft, auxiliary, seed, frozen):
    rng = np.random.default_rng(seed)
    slow = [
        p for n, p in net.named_parameters() if p.requires_grad and n.startswith(("mpnet.", "pooler."))
    ]
    heads = [
        p
        for n, p in net.named_parameters()
        if p.requires_grad and not n.startswith(("mpnet.", "pooler."))
    ]
    opt = torch.optim.AdamW(
        [dict(params=slow, lr=0.00015), dict(params=heads, lr=0.0008)], weight_decay=0.02, fused=True
    )
    batches = math.ceil(len(dom) / 64)
    total = batches * 10

    def rate(step):
        warm = total * 0.1
        return min(1.0, (step + 1) / warm) * (
            0.5 + 0.5 * math.cos(math.pi * max(0.0, step - warm) / (total - warm))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    rates = torch.stack([y[dom == j].mean(0) for j in range(5)]).clamp(0.02, 0.98).logit()
    net.train()
    start = perf_counter()
    for epoch in range(10):
        # Random length buckets retain stochastic batches while limiting padding.
        order = np.argsort(cached.lengths + rng.normal(0, 10, len(dom)))
        for b in rng.permutation(batches):
            ix = order[b * 64 : (b + 1) * 64]
            h, mask = cached.batch(ix)
            gpu_ix = torch.as_tensor(ix, device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hidden = h if frozen else net.suffix(h, mask)
                loss = distillation_loss(
                    net.readout(hidden, mask),
                    y[gpu_ix],
                    dom[gpu_ix],
                    rates,
                    soft[gpu_ix],
                    auxiliary[gpu_ix],
                )
            loss.backward()
            if epoch == 0 and scheduler.last_epoch == 0 and not frozen:
                grad = net.mpnet.encoder.layer[8].attention.attn.q.B.weight.grad
                assert torch.isfinite(grad).all() and grad.abs().sum() > 0
            opt.step()
            scheduler.step()
        print(
            "student",
            seed,
            "frozen" if frozen else "LoRA",
            epoch + 1,
            round(perf_counter() - start, 1),
            flush=True,
        )


def restore_student(track, seed, variant="joint"):
    cp = torch.load(
        OUT / f"student_{track}" / f"{variant}_{seed}.pt", map_location="cpu", weights_only=True
    )
    net = DistilledResidualRouter(adapt=variant != "frozen")
    missing, extra = net.load_state_dict(cp["weights"], strict=False)
    assert not extra and all(k.startswith("mpnet.") for k in missing)
    return net.cuda().eval(), cp


def fit_gate(protocol, bank, track, seed, texts, model_names):
    net, cp = load_vset(track, seed, "joint")
    start = perf_counter()
    p, dev = protocol.support(track, seed), protocol.development(track)
    pool, _ = fit_pool(
        None,
        protocol.dom[p],
        bank.obs.cpu().numpy(),
        texts[p],
        protocol.ids[p],
        model_names,
        seed,
        text_only=True,
    )
    cpu = torch.as_tensor(predict(pool, None, texts[dev]), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        s = bank.support
        zero_domain = track == "release"
        profile = net.encode(
            bank.x[s],
            None if zero_domain else bank.d[s],
            None if zero_domain else history_stats(bank.h[:, s]),
            bank.obs,
        )
        query = net.questions(bank.dev_x)
        mean, std = net.scores(profile, query)
        neural = mean - cp["beta"] * std
        alphas = (0.1, 0.25, 0.5, 0.75, 1.0)
        alpha = max(
            alphas,
            key=lambda a: balanced_accuracy(
                zscore(cpu) + a * zscore(neural), bank.truth, bank.dev_d
            ).item(),
        )
    torch.manual_seed(seed)
    gate = ConfidenceGateMLP().cuda()
    opt = torch.optim.AdamW(gate.parameters(), lr=0.001)
    strength = bank.obs.mean(1)
    for _ in range(300):
        ix = torch.randint(0, len(dev), (256,), device="cuda")
        rank = gate(cpu[:, ix], neural[:, ix], std[:, ix], query[2][ix])
        loss = pair_rank(rank, bank.truth[:, ix], strength)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    torch.save(
        dict(weights=gate.state_dict(), alpha=alpha, train_seconds=perf_counter() - start),
        OUT / f"student_{track}" / f"gate_{seed}.pt",
    )


def run(protocol, seeds, tracks):
    import pandas as pd

    all_names = pd.read_csv(ROOT / "data/raw/model_order.csv").set_index("model_id").model_name
    val_names = all_names.loc[protocol.models["val"]].to_numpy()
    texts = panel_text(protocol.ids, ROOT / "data/raw")
    for track in tracks:
        folder = OUT / f"student_{track}"
        folder.mkdir(exist_ok=True)
        pos = protocol.bank(track)
        dev = protocol.development(track)
        usable = np.r_[pos, dev]
        tokens, pad = tokenize(texts[usable], 256)
        y = protocol.training_grades(track)
        teacher_start = perf_counter()
        soft, aux = teacher(protocol, track, y)
        teacher_seconds = perf_counter() - teacher_start
        labels = torch.tensor(y.T.copy(), device="cuda")
        dom = torch.tensor(protocol.dom[pos], device="cuda")
        for variant in ("joint", "frozen") if track == "main" else ("joint",):
            cached = None
            for seed in seeds:
                path = folder / f"{variant}_{seed}.pt"
                feat = folder / f"{variant}_{seed}_features.npz"
                if not path.exists():
                    torch.manual_seed(seed)
                    net = DistilledResidualRouter(adapt=variant != "frozen").cuda()
                    torch.cuda.reset_peak_memory_stats()
                    start = perf_counter()
                    if cached is None:
                        cached = CachedLayers(net, tokens[: len(pos)], pad, variant == "frozen")
                    fit_student(net, cached, labels, dom, soft, aux, seed, variant == "frozen")
                    torch.cuda.synchronize()
                    torch.save(
                        dict(
                            weights=net.trainable_state(),
                            train_seconds=perf_counter() - start,
                            teacher_seconds=teacher_seconds,
                            peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
                            train_questions=len(pos),
                            epochs=10,
                        ),
                        path,
                    )
                else:
                    net, _ = restore_student(track, seed, variant)
                if not feat.exists():
                    h, q = encode_text(net, tokens, pad)
                    np.savez(feat, positions=usable, pooled=h, skills=q)
                del net
                with np.load(feat) as f:
                    assert np.array_equal(f["positions"], usable)
                    features = torch.zeros(len(texts), 32, device="cuda")
                    features[usable] = torch.tensor(f["skills"], device="cuda")
                bank = Episodes(protocol, track, seed, features)
                train(bank, track, seed, variant)
                if variant == "joint":
                    fit_gate(protocol, bank, track, seed, texts, val_names)
            del cached


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--tracks", nargs="+", choices=("main", "study", "release"), default=("main", "study", "release")
    )
    args = p.parse_args()
    setup(args.device)
    with threadpool_limits(limits=2):
        run(Protocol(), args.seeds, args.tracks)
