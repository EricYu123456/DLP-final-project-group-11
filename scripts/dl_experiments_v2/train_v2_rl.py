"""Simulate 2,000 historical episodes per policy. Reference/query grades enter rewards only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from train_v2_encoder import Protocol, SEEDS, setup
import numpy as np
import torch
from coldstart.dl_router.v2_encoder import ART, gpu, load_encoder
from coldstart.dl_router.v2_rl_prober import (
    COSTS,
    DQNProbingAgentV2,
    PosteriorStateV2,
    ProbeDeck,
    STOP,
    reference_bank,
    reward_accuracy,
    smooth_accuracy,
)


class Simulations:
    def __init__(self, p, seed):
        bank = p.bank("main")
        self.dom = p.dom[bank]
        self.history = gpu(p.training_grades("main"))
        self.total = self.history.sum(0)
        self.incumbent = int(np.flatnonzero(p.models["train"] == 50)[0])
        self.ref = reference_bank(
            self.dom, seed, np.flatnonzero(np.isin(bank, p.support("main", seed)))
        )
        self.eligible = np.setdiff1d(np.arange(len(bank)), self.ref)
        net, cp = load_encoder("main", seed, "v2_mpnet")
        self.reader = PosteriorStateV2(
            net, cp["beta"], gpu(p.x[bank]), gpu(self.dom), self.ref
        )
        with torch.no_grad():
            self.questions = net.questions(self.reader.x)

    def batch(self, agent, mode, cost, rng, epsilon):
        rosters, queries, decks = [], [], []
        for _ in range(20):
            if mode == "pool":
                roster = rng.choice(62, 13, replace=False)
            else:
                roster = [
                    self.incumbent,
                    rng.choice(np.delete(np.arange(62), self.incumbent)),
                ]
            rosters.append(roster)
            queries.append(rng.choice(self.eligible, 256, replace=False))
        labels = self.history[gpu(np.array(rosters))]
        difficulty = (
            ((self.total - labels.sum(1)) / (62 - labels.size(1))).cpu().numpy()
        )
        for rate, q in zip(difficulty, queries):
            decks.append(ProbeDeck(self.dom, rate, np.setdiff1d(self.eligible, q), rng))
        qpos = gpu(np.stack(queries))
        queries_gpu = tuple(v[qpos] for v in self.questions)
        ref_truth = labels[:, :, self.ref]
        truth = labels.gather(2, qpos[:, None, :].expand(-1, labels.size(1), -1))
        active = np.arange(len(decks))
        observed = np.stack([d.warm for d in decks])

        @torch.no_grad()
        def observe(previous):
            idx, pos = gpu(active), gpu(observed)
            y = labels[
                idx[:, None, None],
                torch.arange(labels.size(1), device="cuda")[None, :, None],
                pos[:, None, :],
            ]
            buckets = gpu(
                np.stack([decks[i].bucket[s] for i, s in zip(active, observed)])
            )
            state, profile, leaders, pred = self.reader.observe(
                pos, y, buckets, previous
            )
            score, _ = self.reader.score(profile, tuple(v[idx] for v in queries_gpu))
            return (
                state,
                leaders,
                smooth_accuracy(pred, ref_truth[idx]),
                reward_accuracy(score, truth[idx]),
            )

        state, leaders, ref_acc, query_acc = observe(None)
        warm = query_acc.clone()
        valid = gpu(np.array([d.valid() for d in decks]))
        while len(active):
            with torch.no_grad():
                action = agent.online(state, valid).argmax(1)
                random = (
                    torch.rand_like(valid, dtype=torch.float)
                    .masked_fill(~valid, -1)
                    .argmax(1)
                )
                action = torch.where(
                    torch.rand(len(state), device="cuda") < epsilon, random, action
                )
            actions = action.cpu().numpy()
            stop = actions == STOP
            if stop.any():
                reward = query_acc[stop] - warm[gpu(active[stop])]
                agent.learn(
                    state[stop],
                    valid[stop],
                    action[stop],
                    reward,
                    state[stop],
                    valid[stop],
                    torch.ones_like(reward),
                )
            keep = ~stop
            if not keep.any():
                break
            active = active[keep]
            draws = np.stack([decks[i].draw(a) for i, a in zip(active, actions[keep])])
            observed = np.column_stack((observed[keep], draws))
            next_state, leaders, next_ref, query_acc = observe(leaders[keep])
            next_valid = gpu(np.array([decks[i].valid() for i in active]))
            end = observed.shape[1] == 200
            reward = -cost + 0.25 * (next_ref - ref_acc[keep])
            if end:
                reward += query_acc - warm[gpu(active)]
            agent.learn(
                state[keep],
                valid[keep],
                action[keep],
                reward,
                next_state,
                next_valid,
                torch.full_like(reward, float(end)),
            )
            if end:
                break
            state, valid, ref_acc = next_state, next_valid, next_ref


def fit_seed(seed, costs, device):
    setup(device)
    p = Protocol()
    folder = ART / "rl"
    folder.mkdir(parents=True, exist_ok=True)
    sims = Simulations(p, seed)
    for mode in ("pool", "add_one"):
        for cost in costs:
            path = folder / f"{mode}_{cost}_{seed}.pt"
            if path.is_file():
                assert (
                    torch.load(path, weights_only=True, map_location="cpu")["episodes"]
                    == 2000
                )
                continue
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            agent = DQNProbingAgentV2()
            start = perf_counter()
            torch.cuda.reset_peak_memory_stats()
            for episode in range(0, 2000, 20):
                sims.batch(agent, mode, cost, rng, 1 - 0.95 * min(1, episode / 1600))
            torch.cuda.synchronize()
            cp = dict(
                weights=agent.online.state_dict(),
                episodes=2000,
                transitions=agent.count,
                train_seconds=perf_counter() - start,
                peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            torch.save(cp, path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)
            print(
                seed,
                mode,
                cost,
                agent.count,
                round(cp["train_seconds"], 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--costs", nargs="+", type=float, default=COSTS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=min(3, len(args.seeds))) as workers:
        jobs = [
            workers.submit(fit_seed, seed, args.costs, args.device)
            for seed in args.seeds
        ]
        for job in jobs:
            job.result()
