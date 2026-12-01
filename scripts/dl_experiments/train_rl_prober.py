"""Train the pool and add-one probing agents on simulated historical rosters only."""

import argparse
from time import perf_counter
from train_vset_encoder import Protocol, SEEDS, load_vset, setup
import numpy as np
import torch
from coldstart.dl_router.data_bridge import OUT
from coldstart.dl_router.rl_prober import (
    DQNProbingAgent,
    PosteriorState,
    ProbeDeck,
    STOP,
    reference_bank,
    reward_accuracy,
)


def gpu(x):
    return torch.as_tensor(x, device="cuda")


class Simulations:
    def __init__(self, p, seed):
        bank = p.bank("main")
        self.dom = p.dom[bank]
        self.history = gpu(p.training_grades("main"))
        self.total = self.history.sum(0)
        self.incumbent = int(np.flatnonzero(p.models["train"] == 50)[0])
        self.reference = reference_bank(
            self.dom, seed, np.flatnonzero(np.isin(bank, p.support("main", seed)))
        )
        self.available = np.setdiff1d(np.arange(len(bank)), self.reference)
        net, cp = load_vset("main", seed, "pma")
        self.reader = PosteriorState(net, cp["beta"], gpu(p.x[bank]), gpu(self.dom), self.reference)

    def batch(self, agent, mode, cost, rng, epsilon, batch):
        decks, rosters, queries = [], [], []
        for _ in range(batch):
            if mode == "pool":
                roster = rng.choice(62, 13, replace=False)
            else:
                roster = [self.incumbent, rng.choice(np.delete(np.arange(62), self.incumbent))]
            rosters.append(roster)
            queries.append(rng.choice(self.available, 256, replace=False))
        labels = self.history[gpu(np.array(rosters))]
        difficulty = (self.total - labels.sum(1)) / (62 - labels.shape[1])
        means = difficulty.cpu().numpy()
        for row, q in zip(means, queries):
            decks.append(ProbeDeck(self.dom, row, np.setdiff1d(self.available, q), rng))
        query_ix = gpu(np.stack(queries))
        with torch.no_grad():
            x = self.reader.x[query_ix]
            flat = self.reader.net.questions(x.flatten(0, 1))
            q = (flat[0].reshape(batch, 256, -1), None, flat[2].reshape(batch, 256, -1))
        ref_truth = labels[:, :, self.reference]
        q_truth = labels.gather(2, query_ix[:, None, :].expand(-1, labels.shape[1], -1))
        indices = np.arange(batch)
        observed = np.stack([d.warm for d in decks])

        def observe(previous):
            idx, pos = gpu(indices), gpu(observed)
            grades = labels[idx[:, None, None], models[None, :, None], pos[:, None, :]]
            bucket = np.stack([decks[i].bucket[row] for i, row in zip(indices, observed)])
            state, profile, leaders, pred = self.reader.observe(
                pos, grades, difficulty[idx[:, None], pos], gpu(bucket), previous
            )
            value = reward_accuracy(pred, ref_truth[idx])
            scores, _ = self.reader.score(profile, (q[0][idx], None, q[2][idx]))
            return state, leaders, value, reward_accuracy(scores, q_truth[idx])

        models = torch.arange(labels.shape[1], device="cuda")
        state, leaders, ref_acc, query_acc = observe(None)
        warm_acc = query_acc.clone()
        valid = gpu(np.array([deck.valid() for deck in decks]))
        while len(indices):
            with torch.no_grad():
                action = agent.online(state, valid).argmax(1)
                random = torch.rand_like(valid, dtype=torch.float).masked_fill(~valid, -1).argmax(1)
                action = torch.where(torch.rand(len(state), device="cuda") < epsilon, random, action)
            act = action.cpu().numpy()
            stopped = act == STOP
            if stopped.any():
                agent.learn(
                    state[stopped],
                    valid[stopped],
                    action[stopped],
                    query_acc[stopped] - warm_acc[gpu(indices[stopped])],
                    state[stopped],
                    valid[stopped],
                    torch.ones_like(query_acc[stopped]),
                )
            keep = ~stopped
            if not keep.any():
                break
            indices = indices[keep]
            additions = np.stack([decks[i].draw(a) for i, a in zip(indices, act[keep])])
            observed = np.column_stack((observed[keep], additions))
            next_state, leaders, next_ref, query_acc = observe(leaders[keep])
            next_valid = gpu(np.array([decks[i].valid() for i in indices]))
            end = observed.shape[1] == 200
            reward = -cost + 0.99 * (next_ref - ref_acc[keep])
            if end:
                reward += query_acc - warm_acc[gpu(indices)]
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


def run(p, args):
    folder = OUT / "rl"
    folder.mkdir(exist_ok=True)
    for seed in args.seeds:
        sims = Simulations(p, seed)
        for mode in ("pool", "add_one"):
            for cost in args.costs:
                path = folder / f"{mode}_{cost}_{seed}.pt"
                if path.exists():
                    continue
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                agent = DQNProbingAgent()
                start = perf_counter()
                torch.cuda.reset_peak_memory_stats()
                for episode in range(0, 1500, 20):
                    epsilon = max(0.08, 1 - episode / 1200)
                    sims.batch(agent, mode, cost, rng, epsilon, 20)
                torch.cuda.synchronize()
                seconds = perf_counter() - start
                torch.save(
                    dict(
                        weights=agent.online.state_dict(),
                        episodes=1500,
                        transitions=agent.count,
                        train_seconds=seconds,
                        peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
                    ),
                    path,
                )
                print("RL", seed, mode, cost, agent.count, round(seconds, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--costs", nargs="+", type=float, default=[0.0005, 0.0015, 0.003])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    setup(args.device)
    run(Protocol(), args)
