"""Dueling Double DQN and posterior summaries for the v2 probing environment."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .rl_prober import (
    DuelingDoubleDQN,
    ProbeDeck,
    STOP,
    reference_bank,
    reward_accuracy,
)
from .v2_encoder import bayes_risk

COSTS = (0.001, 0.004, 0.012, 0.03)
INCUMBENTS = {"q100": 50, "q90": 83}


class DuelingDQN43(DuelingDoubleDQN):
    def __init__(self):
        super().__init__()
        self.shared[0] = nn.Linear(43, 128)


class DQNProbingAgentV2:
    def __init__(self):
        self.online = DuelingDQN43().cuda()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.opt = torch.optim.AdamW(self.online.parameters(), lr=0.0003, fused=True)
        self.widths = (43, 16, 1, 1, 43, 16, 1)
        self.replay = torch.empty(50000, sum(self.widths), device="cuda")
        self.count = 0

    def learn(self, state, valid, action, reward, next_state, next_valid, done):
        data = torch.cat(
            (
                state,
                valid,
                action[:, None],
                reward[:, None],
                next_state,
                next_valid,
                done[:, None],
            ),
            1,
        )
        self.replay[
            (torch.arange(len(data), device="cuda") + self.count) % len(self.replay)
        ] = data
        self.count += len(data)
        if self.count < 128:
            return
        ix = torch.randint(min(self.count, len(self.replay)), (128,), device="cuda")
        s, v, a, r, ss, vv, end = self.replay[ix].split(self.widths, 1)
        with torch.no_grad():
            best = self.online(ss, vv.bool()).argmax(1, keepdim=True)
            target = r + 0.99 * (1 - end) * self.target(ss, vv.bool()).gather(1, best)
        loss = F.smooth_l1_loss(self.online(s, v.bool()).gather(1, a.long()), target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target.parameters()), list(self.online.parameters()), 0.005
            )


class PosteriorStateV2:
    def __init__(self, net, beta, x, domain, reference):
        self.net, self.beta, self.x, self.domain = net, beta, x, domain
        with torch.no_grad():
            self.ref = net.questions(x[reference])

    def score(self, profile, query):
        mean, std = self.net.scores(profile, query)
        return mean - self.beta * std, std

    @torch.no_grad()
    def observe(self, pos, y, bucket_ids, previous):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            profile = self.net.encode(self.x[pos], self.domain[pos], y)
        mean, std = self.net.scores(profile, self.ref)
        score = mean - self.beta * std
        values, indices = score.topk(2, dim=1)
        gap = values[:, 0] - values[:, 1]
        risk = std.gather(1, indices).sum(1)
        sigma = (0.5 * profile[-1]).exp().mean(-1)
        leaders = score.mean(2).topk(2, dim=1).indices
        entropy = -(score.softmax(1) * score.log_softmax(1)).sum(1)
        changed = (
            (indices != (indices if previous is None else previous)).float().mean(2)
        )
        summary = torch.stack(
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
        observed = (onehot * y.mean(1).unsqueeze(-1)).sum(1) / count.clamp_min(1)
        flip, _ = bayes_risk(mean, std, self.ref[1])
        state = torch.cat(
            (
                summary,
                count / 200,
                torch.where(count > 0, observed, 0.5),
                torch.full_like(count[:, :1], pos.size(1) / 200),
                flip.mean(1, keepdim=True),
                flip.amax(1, keepdim=True),
            ),
            1,
        )
        return state, profile, indices, score


def smooth_accuracy(scores, labels):
    return ((scores / 0.25).softmax(1) * labels).sum(1).mean(-1)
