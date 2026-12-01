"""Pool-relative variational model for an unordered panel of candidate responses."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data_bridge import OUT, ROOT

ART = ROOT / "artifacts/dl_extensions_v2"
REPORT = ROOT / "reports/dl_extensions_v2"
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def gpu(x):
    return torch.as_tensor(x, device="cuda")


def lora_features(track, seed, dataset, ids, positions=None):
    path = OUT / f"student_{track}/joint_{seed}_{dataset}.npz"
    with np.load(path) as f:
        if positions is None:
            assert np.array_equal(f["prompt_ids"], ids), path
        else:
            assert np.array_equal(f["positions"], positions), path
            if "prompt_ids" in f:
                assert np.array_equal(f["prompt_ids"], ids[positions]), path
        h, skills = f["pooled"], f["skills"]
        n = len(ids) if positions is None else len(positions)
        assert h.shape == (n, 768) and skills.shape == (n, 32)
        x = gpu(np.concatenate((h, skills), axis=1)).float()
    if positions is None:
        return x
    full = x.new_empty(len(ids), 800)
    full[positions] = x
    return full


def training_features(p, track, seed):
    if track == "release":
        usable = np.r_[p.bank(track), p.development(track)]
        return lora_features(track, seed, "features", p.ids, usable)
    return lora_features(track, seed, "five_tasks", p.ids)


def panel_relative_stats(y, obs_mask=None):
    """Return seven per-cell features and the smoothed model log odds. Axes [..., M, k]."""
    k = y.size(-1)
    if obs_mask is None:
        total = y.sum(-2, keepdim=True)
        mean = total / y.size(-2)
        peers = (total - y) / (y.size(-2) - 1)
        diff = y - peers
        residual = diff - diff.mean(-1, keepdim=True)
        n = k
    else:
        y = y.masked_fill(~obs_mask, 0.0)
        count = obs_mask.sum(-2, keepdim=True)
        total = y.sum(-2, keepdim=True)
        mean = total / count.clamp_min(1)
        others = count - obs_mask.long()
        peers = (total - y) / others.clamp_min(1)
        comparable = obs_mask & (others > 0)
        diff = (y - peers) * comparable
        n = obs_mask.sum(-1, keepdim=True)
        # A solitary response informs overall strength but cannot establish a relative advantage.
        center = diff.sum(-1, keepdim=True) / comparable.sum(
            -1, keepdim=True
        ).clamp_min(1)
        residual = (diff - center) * comparable
    sd = (mean * (1 - mean)).clamp_min(0).sqrt().expand_as(y)
    stats = torch.stack(
        (
            y,
            2 * y - 1,
            diff,
            residual,
            peers,
            sd,
            torch.full_like(y, math.log(k / 200)),
        ),
        -1,
    )
    return stats, ((y.sum(-1, keepdim=True) + 1) / (n + 2)).logit()


class ProbeTokenizerV2(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width + 12, 192)
        self.tail = nn.Sequential(
            nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.1), nn.Linear(192, 192)
        )

    def forward(self, x, domain_ids, stats):
        dom = (
            x.new_zeros(*x.shape[:-1], 5)
            if domain_ids is None
            else F.one_hot(domain_ids, 5).to(x)
        )
        if self.training and domain_ids is not None:
            dom = dom * (torch.rand((*dom.shape[:-2], 1, 1), device=x.device) >= 0.35)
        # Factor the shared text/domain projection out of the M rows of the same panel.
        w = self.proj.weight
        shared = F.linear(torch.cat((x, dom), -1), w[:, :-7], self.proj.bias)
        return self.tail(shared.unsqueeze(-3) + F.linear(stats, w[:, -7:]))


class GatedDeepSetsPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 1))
        self.output = nn.Sequential(nn.Linear(576, 192), nn.LayerNorm(192), nn.GELU())

    def forward(self, h, mask):
        attn = self.weights(h)
        if mask is None:
            mean, maximum = h.mean(-2), h.amax(-2)
        else:
            mask = mask.unsqueeze(-1)
            attn = attn.masked_fill(~mask, torch.finfo(attn.dtype).min)
            mean = (h * mask).sum(-2) / mask.sum(-2).clamp_min(1)
            maximum = torch.where(
                mask.any(-2), h.masked_fill(~mask, -torch.inf).amax(-2), 0.0
            )
            h = h * mask
        weighted = (attn.softmax(-2) * h).sum(-2)
        return self.output(torch.cat((weighted, mean, maximum), -1))


class QuestionHeadV2(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU())
        self.skill = nn.Linear(192, 32)
        self.bias = nn.Linear(192, 1)
        self.domain = nn.Linear(192, 5)

    def forward(self, x):
        h = self.hidden(x)
        return (
            F.normalize(self.skill(h).float(), dim=-1),
            self.bias(h).squeeze(-1).float(),
            self.domain(h).float(),
        )


class PoolAwareVSet(nn.Module):
    def __init__(self, width, cross=True):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.tokenizer = ProbeTokenizerV2(width)
        self.pool = GatedDeepSetsPooling()
        self.cross = (
            nn.TransformerEncoderLayer(
                192, 4, 384, 0.15, "gelu", batch_first=True, norm_first=True
            )
            if cross
            else None
        )
        self.residual = nn.Sequential(
            nn.Linear(194, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 192)
        )
        self.posterior = nn.Linear(192, 70)
        self.question = QuestionHeadV2(width)
        self.log_scale = nn.Parameter(torch.tensor(math.log(3.0)))

    def encode(self, x, domain_ids, y, obs_mask=None):
        stats, odds = panel_relative_stats(y.float(), obs_mask)
        h = self.pool(
            self.tokenizer((x - self.center) / self.scale, domain_ids, stats), obs_mask
        )
        if self.cross is not None:
            h = h + self.cross(h)
        budget = torch.full_like(odds, math.log(y.size(-1) / 200))
        h = h + self.residual(torch.cat((h, budget, odds), -1))
        dg, anchor, mu, lv = self.posterior(h).float().split((1, 5, 32, 32), dim=-1)
        return (
            dg + odds,
            anchor if domain_ids is not None else torch.zeros_like(anchor),
            mu - mu.mean(-2, keepdim=True),
            lv.clamp(-5.0, 1.5),
        )

    def questions(self, x):
        return self.question((x - self.center) / self.scale)

    def scores(self, profile, query):
        g, anchor, mu, lv = profile
        skill, _, dom = query
        q = skill.transpose(-2, -1)
        scale = self.log_scale.exp()
        mean = g + anchor @ dom.softmax(-1).transpose(-2, -1) + scale * (mu @ q)
        std = scale * (lv.exp() @ q.square() + 1e-6).sqrt()
        return mean.float(), std.float()


def bayes_risk(mean, std, bias):
    values, indices = mean.topk(2, dim=-2)
    s1, s2 = std.gather(-2, indices).unbind(-2)
    m1, m2 = values.unbind(-2)
    flip = 0.5 * torch.erfc((m1 - m2) / (2 * (s1.square() + s2.square() + 1e-6)).sqrt())
    p = (
        ((m1 + bias) / (1 + math.pi / 8 * s1.square()).sqrt())
        .sigmoid()
        .clamp(1e-7, 1 - 1e-7)
    )
    return flip, -(p * p.log() + (1 - p) * torch.log1p(-p))


def list_loss(scores, labels):
    wins = labels.sum(0)
    mixed = (wins > 0) & (wins < labels.shape[0])
    ce = -(scores.log_softmax(0) * labels).sum(0) / wins.clamp_min(1.0)
    return (ce * mixed).sum() / mixed.sum().clamp_min(1)


def episode_loss(net, x, dom, y, s, q, models, samples, kl_weight):
    profile = net.encode(x[s], dom[s], y[models[:, None], s])
    questions = net.questions(x[q])
    mean, std = net.scores(profile, questions)
    eps = torch.randn(samples, *mean.shape, device=mean.device)
    logits = mean + questions[1] + std * eps
    labels = y[models[:, None], q]
    # BCE of the mixture in log space is stable even for extreme episode logits.
    signed = torch.where(labels.bool(), logits, -logits)
    nll = math.log(samples) - F.logsigmoid(signed).logsumexp(0).mean()
    mu, lv = profile[-2:]
    kl = 0.5 * (mu.square() + lv.exp() - 1 - lv).sum(-1).mean()
    return (
        nll
        + 0.35 * list_loss(mean, labels)
        + kl_weight * kl
        + 0.1 * F.cross_entropy(questions[2], dom[q])
    )


def load_encoder(track, seed, variant):
    cp = torch.load(
        ART / track / f"{variant}_{seed}.pt", map_location="cpu", weights_only=True
    )
    net = PoolAwareVSet(**cp["spec"]).cuda()
    net.load_state_dict(cp["weights"])
    return net.eval(), cp
