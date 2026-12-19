"""Learn which graded questions predict relative performance on a new prompt."""

from torch import nn
from torch.nn import functional as F


class ProbeAttention(nn.Module):
    def __init__(self, width=768):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(width, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 32)
        )

    def forward(self, probes, queries):
        key = F.normalize(self.project(probes), dim=-1)
        query = F.normalize(self.project(queries), dim=-1)
        return (8 * (query @ key.T)).softmax(-1)


def domain_average(weights, domains):
    """Keep the attention mass per domain, remove within-domain preferences."""
    membership = F.one_hot(domains, 5).to(weights)
    return ((weights @ membership) / membership.sum(0)) @ membership.T


def fixed_weights(domains, mass):
    return mass[domains] / domains.bincount()[domains]


def residual_scores(grades, prior, weights, penalty):
    # Subtracting the same pooled answer rate from every model leaves ranks intact.
    baseline = grades @ prior
    local = grades @ weights.T
    # 1/sum(w²) is the effective number of observations in a weighted mean.
    strength = 1 / (1 + penalty * weights.square().sum(-1))
    return baseline[:, None] + strength * (local - baseline[:, None])


def relative_loss(weights, support, truth):
    """Penalize errors in between-model contrasts, removing shared item difficulty."""
    error = support @ weights.T - truth
    return (error - error.mean(0)).square().mean()
