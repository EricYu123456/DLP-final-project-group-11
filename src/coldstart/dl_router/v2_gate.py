"""Domain-independent features for a per-question convex combination."""

import math

import torch
from torch import nn

from .distilled_residual import zscore
from .v2_encoder import ART, bayes_risk

ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def entropy(logits, dim):
    p = logits.softmax(dim)
    return -(p * logits.log_softmax(dim)).sum(dim) / math.log(logits.size(dim))


def gate_inputs(cpu, mean, std, query, beta, k, domain_anchor):
    dl = mean - beta * std
    base, neural = zscore(cpu), zscore(dl)
    top_c, top_d = base.topk(2, dim=0), neural.topk(2, dim=0)
    s = std.gather(0, mean.argmax(0, keepdim=True))[0]
    flip, _ = bayes_risk(mean, std, query[1])
    f = torch.stack(
        (
            torch.full_like(s, math.log(k / 200)),
            torch.full_like(s, k / 200),
            torch.full_like(s, math.log(len(cpu) / 20)),
            top_c.values[0] - top_c.values[1],
            entropy(base, 0),
            cpu.std(0, unbiased=False).log1p(),
            top_d.values[0] - top_d.values[1],
            entropy(neural, 0),
            dl.std(0, unbiased=False).log1p(),
            s,
            flip,
            (top_c.indices[0] == top_d.indices[0]).float(),
            entropy(query[2], -1) if domain_anchor else torch.ones_like(s),
        ),
        -1,
    )
    return base, neural, f


class BudgetAwareGateMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(13, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(48, 24),
            nn.GELU(),
            nn.Linear(24, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def load_gate(track, seed):
    cp = torch.load(
        ART / track / f"gate_{seed}.pt", weights_only=True, map_location="cpu"
    )
    gate = BudgetAwareGateMLP().cuda()
    gate.load_state_dict(cp["weights"])
    return gate.eval(), cp["per_budget_alpha"]
