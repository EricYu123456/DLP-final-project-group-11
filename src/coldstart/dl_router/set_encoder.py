"""Permutation-invariant variational model profiles and episodic routing loss."""

import math
import torch
from torch import nn
from torch.nn import functional as F

BETAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def history_stats(history):
    mean = history.mean(0)
    return torch.stack((mean, history.std(0, unbiased=False), mean.clamp(0.02, 0.98).logit()), -1)


class ProbeTokenizer(nn.Module):
    def __init__(self, width, domains, hidden):
        super().__init__()
        self.domains = domains
        self.proj = nn.Sequential(
            nn.Linear(width + domains + 6, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x, domain, stats, y):
        if stats is None:
            stats = x.new_tensor([0.5, 0.25, 0]).expand(*x.shape[:-1], 3)
        d = (
            x.new_zeros(*x.shape[:-1], self.domains)
            if domain is None
            else F.one_hot(domain, self.domains).to(x)
        )
        if self.training:
            d = d * (torch.rand((*x.shape[:-1], 1), device=x.device) >= 0.3)
        base = torch.cat((x, d, stats), -1).unsqueeze(-3).expand(*y.shape, -1)
        outcome = torch.stack((y, 2 * y - 1, y - stats[..., 0].unsqueeze(-2)), -1)
        return self.proj(torch.cat((base, outcome), -1))


class DeepSetsPooling(nn.Module):
    def forward(self, h, mask):
        if mask is None:
            return torch.cat((h.mean(1), h.amax(1)), -1)
        valid = ~mask.unsqueeze(-1)
        return torch.cat(
            ((h * valid).sum(1) / valid.sum(1), h.masked_fill(~valid, -torch.inf).amax(1)), -1
        )


class QuestionHead(nn.Module):
    def __init__(self, width, rank, domains):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU())
        self.skill = nn.Linear(192, rank)
        self.bias = nn.Linear(192, 1)
        self.domain = nn.Linear(192, domains)

    def forward(self, x):
        h = self.proj(x)
        return self.skill(h).tanh() / math.sqrt(self.skill.out_features), self.bias(h).T, self.domain(h)


class VSetOnboardingEncoder(nn.Module):
    def __init__(self, width=768, pooling="pma", domains=5, rank=32):
        super().__init__()
        self.rank = rank
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.tokenizer = ProbeTokenizer(width, domains, 192)
        self.pooling = pooling
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(192, 4, 384, 0.15, "gelu", batch_first=True, norm_first=True),
            2,
            enable_nested_tensor=False,
        )
        if pooling == "pma":
            self.seeds = nn.Parameter(torch.randn(4, 192) * 0.05)
            self.attention = nn.MultiheadAttention(192, 4, batch_first=True)
        else:
            self.deep_sets = DeepSetsPooling()
        self.project = nn.Linear(768 if pooling == "pma" else 384, 192)
        self.residual = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 192), nn.GELU(), nn.Linear(192, 192)
        )
        self.posterior = nn.Linear(192, 2 * rank + domains)
        self.question_head = QuestionHead(width, rank, domains)

    def normalize(self, x):
        return (x - self.center) / self.scale

    def encode(self, x, domain_ids, stats, grades, pad_mask=None):
        h = self.tokenizer(self.normalize(x), domain_ids, stats, grades)
        leading = h.shape[:-2]
        h = h.reshape(-1, *h.shape[-2:])
        if pad_mask is not None:
            pad_mask = pad_mask.reshape(-1, h.shape[1])
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        if self.pooling == "pma":
            h = self.attention(
                self.seeds.expand(len(h), -1, -1), h, h, key_padding_mask=pad_mask, need_weights=False
            )[0].flatten(1)
        else:
            h = self.deep_sets(h, pad_mask)
        h = self.project(h)
        mu, logvar, anchor = (
            self.posterior(h + self.residual(h))
            .reshape(*leading, -1)
            .float()
            .split((self.rank, self.rank, self.tokenizer.domains), -1)
        )
        return mu, logvar.clamp(-6, 2), anchor

    def questions(self, x):
        return tuple(t.float() for t in self.question_head(self.normalize(x)))

    @staticmethod
    def scores(profile, query):
        mu, logvar, anchor = profile
        skill, _, dom = query
        mean = mu @ skill.T + anchor @ dom.softmax(-1).T
        std = (logvar.exp() @ skill.square().T + 1e-6).sqrt()
        return mean, std


def pair_rank(logits, y, strength):
    # Only correctly ordered binary-label pairs receive weight.
    weight = (y[:, None, :] > y[None, :, :]) * (1 + strength[:, None] * strength[None, :]).unsqueeze(-1)
    return (weight * F.softplus(logits[None, :, :] - logits[:, None, :])).sum() / weight.sum().clamp_min(
        1
    )


def episode_loss(net, x, d, h, support, query, targets, peers, strength, rank_weight, kl_weight):
    y = h[targets]
    stats = history_stats(h[peers][:, support])
    mu, lv, anchor = net.encode(x[support], d[support], stats, y[:, support])
    skill, difficulty, dom = net.questions(x[query])
    z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
    logits = (z @ skill.T + anchor @ dom.softmax(-1).T + difficulty).float()
    target = y[:, query]
    kl = 0.5 * (lv.exp() + mu.square() - 1 - lv).sum(-1).mean()
    return (
        F.binary_cross_entropy_with_logits(logits, target)
        + rank_weight * pair_rank(logits, target, strength[targets])
        + kl_weight * kl
        + 0.1 * F.cross_entropy(dom, d[query])
    )
