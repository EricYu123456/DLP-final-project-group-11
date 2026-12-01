"""Fit the variational set encoder on independent train, study and release banks."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import torch

from coldstart.dl_router.data_bridge import OUT, Protocol, SEEDS, balanced_accuracy, setup
from coldstart.dl_router.set_encoder import BETAS, VSetOnboardingEncoder, episode_loss, history_stats


class Episodes:
    def __init__(self, protocol, track, seed, features):
        bank = protocol.bank(track)
        dev = protocol.development(track)
        panel = protocol.support(track, seed)
        local = {v: i for i, v in enumerate(bank)}
        self.support = torch.tensor([local[v] for v in panel], device="cuda")
        self.x, self.dev_x = features[bank], features[dev]
        self.h = torch.tensor(protocol.training_grades(track), device="cuda")
        self.d, self.dev_d = [torch.tensor(protocol.dom[pos], device="cuda") for pos in (bank, dev)]
        self.obs, self.truth = [
            torch.tensor(v, device="cuda") for v in protocol.validation_grades(track, seed)
        ]
        self.strength = torch.stack([self.h[:, self.d == j].mean(1) for j in range(5)]).mean(0)
        self.prob = torch.softmax(8 * self.strength, dim=0).cpu().numpy().astype(float)
        self.prob /= self.prob.sum()

    @torch.no_grad()
    def validate(self, net):
        net.eval()
        curves = []
        query = net.questions(self.dev_x)
        for k in (50, 100, 200):
            s = self.support[:k]
            profile = net.encode(self.x[s], self.d[s], history_stats(self.h[:, s]), self.obs[:, :k])
            mean, std = net.scores(profile, query)
            curves.append(
                torch.stack([balanced_accuracy(mean - b * std, self.truth, self.dev_d) for b in BETAS])
            )
        return torch.stack(curves).mean(0).tolist()


def train(bank, track, seed, variant, steps=4000, init=None):
    path = OUT / f"vset_{track}" / f"{variant}_{seed}.pt"
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if (
            cached.get("completed_steps") == steps
            and "encoder.layers.0.norm1.weight" in cached["weights"]
        ):
            return
    path.parent.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pooling = "deepsets" if variant == "deepsets" else "pma"
    spec = dict(width=bank.x.shape[1], pooling=pooling)
    net = VSetOnboardingEncoder(**spec).cuda()
    if init is not None:
        net.load_state_dict(init)
    net.center.copy_(bank.x.mean(0))
    net.scale.copy_(bank.x.std(0).clamp_min(1e-5))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    net.eval()
    if variant == "pma" and seed == 11:
        with torch.no_grad():
            torch.set_float32_matmul_precision("highest")
            ix = bank.support[:20]

            def profile(ix):
                return net.encode(
                    bank.x[ix], bank.d[ix], history_stats(bank.h[16:, ix]), bank.h[:16, ix]
                )

            for a, b in zip(profile(ix), profile(ix.flip(0))):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
            torch.set_float32_matmul_precision("high")
    best = -1
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        net.train()
        target = rng.choice(62, 16, replace=False, p=bank.prob if step % 2 else None)
        peers = np.setdiff1d(np.arange(62), target)
        k = int(rng.choice([15, 25, 40, 60, 100, 150, 200]))
        pos = rng.choice(len(bank.x), k + 256, replace=False)
        s, q, models, hist = [
            torch.as_tensor(a, device="cuda") for a in (pos[:k], pos[k:], target, peers)
        ]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = episode_loss(
                net,
                bank.x,
                bank.d,
                bank.h,
                s,
                q,
                models,
                hist,
                bank.strength,
                0 if variant == "bce" else 0.8,
                0.001 * min(1, step / (0.3 * steps)),
            )
        loss.backward()
        if step == 1:
            grad = net.tokenizer.proj[0].weight.grad
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        opt.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            curve = bank.validate(net)
            if max(curve) > best:
                best = max(curve)
                ckpt = dict(
                    spec=spec,
                    weights={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    beta=BETAS[np.argmax(curve)],
                    dev_macro=best,
                    dev_beta_curve=curve,
                    best_step=step,
                    track=track,
                    seed=seed,
                    train_questions=len(bank.x),
                )
            if step == steps:
                ckpt.update(
                    completed_steps=steps,
                    train_seconds=perf_counter() - start,
                    peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
                )
                torch.save(ckpt, path)
            print(
                track, seed, variant, step, round(best, 5), round(perf_counter() - start, 1), flush=True
            )


def load_vset(track, seed, variant):
    cp = torch.load(
        OUT / f"vset_{track}" / f"{variant}_{seed}.pt", map_location="cpu", weights_only=True
    )
    net = VSetOnboardingEncoder(**cp["spec"]).cuda()
    net.load_state_dict(cp["weights"])
    return net.eval(), cp


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    setup(args.device)
    protocol = Protocol()
    features = torch.tensor(protocol.x, device="cuda")
    for track in ("main", "study", "release"):
        for seed in args.seeds:
            bank = Episodes(protocol, track, seed, features)
            for variant in ("pma", "deepsets", "bce") if track == "main" else ("pma",):
                train(bank, track, seed, variant)
