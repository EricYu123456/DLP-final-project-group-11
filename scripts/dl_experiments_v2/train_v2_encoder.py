"""Fit the 24 independent v2 encoders on their respective clean banks."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import torch

from coldstart.dl_router.data_bridge import BUDGETS, Protocol, SEEDS, setup
from coldstart.dl_router.v2_encoder import (
    ART,
    BETAS,
    PoolAwareVSet,
    episode_loss,
    gpu,
    training_features,
)

STEPS = 4500
VARIANTS = ("v2_mpnet", "v2_lora", "v2_no_cross", "v2_no_mc")


@torch.no_grad()
def check_permutations(net, x, dom, y):
    net.eval()
    torch.set_float32_matmul_precision("highest")
    try:
        mask = torch.ones_like(y, dtype=torch.bool)
        mask[0, ::3] = False
        base = net.encode(x, dom, y, mask)
        reversed_probes = net.encode(x.flip(0), dom.flip(0), y.flip(1), mask.flip(1))
        reversed_models = net.encode(x, dom, y.flip(0), mask.flip(0))
        for a, b, c in zip(base, reversed_probes, reversed_models):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=0)
            torch.testing.assert_close(a, c.flip(0), atol=1e-4, rtol=0)
    finally:
        torch.set_float32_matmul_precision("high")


class Bank:
    def __init__(self, p, track, seed):
        self.track = track
        self.bank, self.dev = p.bank(track), p.development(track)
        panel = p.support(track, seed)
        p.check(self.bank, self.dev)
        assert np.isin(panel, self.bank).all()
        if track == "study":
            assert len(self.bank) == 4376
        self.support = gpu(panel)
        self.dom = gpu(p.dom[self.bank])
        self.support_dom = gpu(p.dom[panel])
        self.dev_dom = gpu(p.dom[self.dev])
        self.y = gpu(p.training_grades(track)).float()
        self.obs, self.truth = [
            gpu(v).float() for v in p.validation_grades(track, seed)
        ]
        strength = torch.stack(
            [self.y[:, self.dom == d].mean(1) for d in range(5)]
        ).mean(0)
        self.prob = (8 * strength.double()).softmax(0).cpu().numpy()

    @torch.no_grad()
    def validate(self, net, x):
        net.eval()
        query = net.questions(x[self.dev])
        weights = 1 / self.dev_dom.bincount()[self.dev_dom].float() / 5
        beta = x.new_tensor(BETAS)[:, None, None]
        curves = []
        for k in BUDGETS:
            dom = None if self.track == "release" else self.support_dom[:k]
            profile = net.encode(x[self.support[:k]], dom, self.obs[:, :k])
            mean, std = net.scores(profile, query)
            choices = (mean - beta * std).argmax(1)
            curves.append((self.truth.gather(0, choices) * weights).sum(1))
        return torch.stack(curves).mean(0).tolist()


def train(bank, features, seed, variant):
    path = ART / bank.track / f"{variant}_{seed}.pt"
    if path.is_file():
        assert (
            torch.load(path, map_location="cpu", weights_only=True)["completed_steps"]
            == STEPS
        )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = features[bank.bank]
    spec = dict(width=x.shape[1], cross=variant != "v2_no_cross")
    net = PoolAwareVSet(**spec).cuda()
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(1e-5))
    check_permutations(net, x[:20], bank.dom[:20], bank.y[:8, :20])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    best = -1.0
    t = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, STEPS + 1):
        net.train()
        m = int(rng.choice((8, 13, 24, 36)))
        k = int(rng.choice((15, *BUDGETS)))
        model = gpu(
            rng.choice(
                len(bank.y),
                m,
                replace=False,
                p=bank.prob if rng.random() < 0.5 else None,
            )
        )
        pos = gpu(rng.choice(len(x), k + 256, replace=False))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = episode_loss(
                net,
                x,
                bank.dom,
                bank.y,
                pos[:k],
                pos[k:],
                model,
                1 if variant == "v2_no_mc" else 8,
                0.002 * min(1, step / (0.3 * STEPS)),
            )
        loss.backward()
        if step == 1:
            for grad in (
                net.tokenizer.proj.weight.grad,
                net.posterior.weight.grad[-32:],
            ):
                assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        opt.step()
        schedule.step()
        if step % 250 == 0:
            curve = bank.validate(net, features)
            if max(curve) > best:
                best = max(curve)
                cp = dict(
                    spec=spec,
                    weights={
                        k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                    },
                    beta=BETAS[np.argmax(curve)],
                    dev_beta_curve=curve,
                    best_step=step,
                    dev_macro=best,
                )
            if step == 250 or step % 1500 == 0:
                print(
                    bank.track,
                    seed,
                    variant,
                    step,
                    round(best, 5),
                    round(perf_counter() - t, 1),
                    flush=True,
                )
    cp.update(
        completed_steps=STEPS,
        train_questions=len(x),
        seed=seed,
        train_seconds=perf_counter() - t,
        peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    torch.save(cp, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    setup(args.device)
    protocol = Protocol()
    raw = gpu(protocol.x)
    for track in ("main", "study", "release"):
        for seed in args.seeds:
            bank = Bank(protocol, track, seed)
            for variant in VARIANTS if track == "main" else VARIANTS[:2]:
                features = (
                    training_features(protocol, track, seed)
                    if variant == "v2_lora"
                    else raw
                )
                train(bank, features, seed, variant)
