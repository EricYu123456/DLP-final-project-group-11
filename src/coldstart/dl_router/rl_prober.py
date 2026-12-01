"""Bucketed probing with frozen variational profiles and a masked Double DQN."""

from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STOP = 15


class DuelingDoubleDQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(41, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        def head(n):
            return nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n))

        self.value, self.advantage = head(1), head(16)

    def forward(self, state, valid):
        h = self.shared(state)
        a = self.advantage(h)
        q = self.value(h) + a - (a * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True)
        return q.masked_fill(~valid, -torch.inf)


class DQNProbingAgent:
    def __init__(self):
        self.online = DuelingDoubleDQN().cuda()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.opt = torch.optim.AdamW(self.online.parameters(), lr=0.0003)
        self.replay = torch.empty(50000, 41 * 2 + 16 * 2 + 3, device="cuda")
        self.count = 0

    def learn(self, state, valid, action, reward, next_state, next_valid, done):
        samples = torch.cat(
            [state, valid, action[:, None], reward[:, None], next_state, next_valid, done[:, None]], 1
        )
        self.replay[(torch.arange(len(samples), device="cuda") + self.count) % 50000] = samples
        self.count += len(samples)
        if self.count < 128:
            return
        batch = self.replay[torch.randint(min(50000, self.count), (128,), device="cuda")]
        s, v, a, r, ss, vv, terminal = batch.split([41, 16, 1, 1, 41, 16, 1], dim=1)
        with torch.no_grad():
            best = self.online(ss, vv.bool()).argmax(1, keepdim=True)
            target = r + 0.99 * (1 - terminal) * self.target(ss, vv.bool()).gather(1, best)
        loss = F.smooth_l1_loss(self.online(s, v.bool()).gather(1, a.long()), target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.online.parameters()), 0.005)


def buckets(domain, difficulty, available):
    result = np.empty(len(domain), int)
    result.fill(-1)
    for d in range(5):
        rows = available[domain[available] == d]
        ordered = rows[np.argsort(difficulty[rows], kind="stable")]
        for j, block in enumerate(np.array_split(ordered, 3)):
            result[block] = d * 3 + j
    return result


class ProbeDeck:
    def __init__(self, domain, difficulty, available, rng):
        self.bucket = buckets(domain, difficulty, available)
        self.warm = np.concatenate(
            [rng.choice(available[domain[available] == d], 2, replace=False) for d in range(5)]
        )
        remaining = rng.permutation(np.setdiff1d(available, self.warm))
        self.cards = [remaining[self.bucket[remaining] == i] for i in range(15)]
        self.used = np.zeros(15, int)
        # Balanced random control shares its warm-up and its candidate question bank.
        by_domain = [remaining[domain[remaining] == d][:38] for d in range(5)]
        self.balanced = np.r_[self.warm, np.stack(by_domain, 1).ravel()]

    def valid(self):
        return [n + 5 <= len(cards) for n, cards in zip(self.used, self.cards)] + [True]

    def draw(self, action):
        n = self.used[action]
        self.used[action] += 5
        return self.cards[action][n : n + 5]


class PosteriorState:
    """Evaluate many same-length episodes in one CUDA forward. No reference grades enter state."""

    def __init__(self, net, beta, x, domain, reference):
        self.net, self.beta = net, beta
        self.x, self.domain = x, domain
        with torch.no_grad():
            self.ref = net.questions(x[reference])

    @torch.no_grad()
    def observe(self, pos, y, difficulty, bucket_ids, previous):
        # pos [E,k], y [E,M,k]. The caller reveals exactly the selected cells.
        mean = difficulty
        stats = torch.stack(
            (mean, (mean * (1 - mean)).clamp_min(0).sqrt(), mean.clamp(0.02, 0.98).logit()), -1
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            profile = self.net.encode(self.x[pos], self.domain[pos], stats, y)
        pred, std = self.score(profile, self.ref)
        top = pred.topk(2, dim=1)
        gap = top.values[:, 0] - top.values[:, 1]
        risk = std.gather(1, top.indices).sum(1)
        sigma = (0.5 * profile[1]).exp().mean(-1)
        leaders = pred.mean(2).topk(2, dim=1).indices
        prob = pred.softmax(1)
        entropy = -(prob * prob.clamp_min(1e-9).log()).sum(1)
        last = top.indices if previous is None else previous
        changed = (last != top.indices).float().mean(2)
        summaries = torch.stack(
            (
                sigma.mean(1),
                sigma.amax(1),
                sigma.quantile(0.75, dim=1),
                sigma.gather(1, leaders).mean(1),
                gap.mean(1),
                (risk > gap).float().mean(1),
                entropy.mean(1),
                entropy.std(1),
                changed[:, 0],
                changed[:, 1],
            ),
            1,
        )
        onehot = F.one_hot(bucket_ids.long(), 15).float()
        count = onehot.sum(1)
        observed = (onehot * y.mean(1)[:, :, None]).sum(1) / count.clamp_min(1)
        state = torch.cat(
            (
                summaries,
                count / 200,
                torch.where(count > 0, observed, 0.5),
                torch.full_like(count[:, :1], pos.shape[1] / 200),
            ),
            1,
        )
        return state, profile, top.indices, pred

    def score(self, profile, query):
        mu, lv, anchor = profile
        skill, _, dom = query
        # Training queries can differ per episode.
        skill_t = skill.transpose(-1, -2)
        mean = mu @ skill_t + anchor @ dom.softmax(-1).transpose(-1, -2)
        std = (lv.exp() @ skill_t.square() + 1e-6).sqrt()
        return mean - self.beta * std, std


def reference_bank(domain, seed, excluded):
    rng = np.random.default_rng(seed + 889)
    bank = np.setdiff1d(np.arange(len(domain)), excluded)
    return np.concatenate([rng.choice(bank[domain[bank] == d], 32, replace=False) for d in range(5)])


def reward_accuracy(scores, labels):
    return labels.gather(1, scores.argmax(1, keepdim=True)).squeeze(1).mean(-1)
