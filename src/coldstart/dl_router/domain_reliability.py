"""Separate shared model strength from reproducible differences across domains."""

import re

import torch
from torch import nn


def normalize(text, keep_choices):
    text = re.sub(r"^The following are multiple choice questions [^\n]+\n", "", text)
    text = re.split(r"(?:^|\n)Q:\s*", text)[-1]
    text = re.sub(r"(?m)^(?:Question|Passage|Choices):[ \t]*", "", text)
    text = re.sub(r"\n(?:A|Answer):\s*$", "", text)
    markers = list(re.finditer(r"(?m)^[ \t]*([A-D])\.[ \t]*", text))[-4:]
    if [m[1] for m in markers] == list("ABCD"):
        if keep_choices:
            text = re.sub(r"(?m)^[ \t]*[A-D]\.[ \t]*", " ", text)
        else:
            text = text[: markers[0].start()]
    text = " ".join(text.lower().split())
    return re.sub(r" +([.,?!:])", r"\1", text)


def domain_net(n_domains=5):
    return nn.Sequential(
        nn.Linear(768, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, n_domains)
    )


def train_domain_net(x, dom, seed, linear=False):
    torch.manual_seed(seed)
    net = (nn.Linear(x.shape[1], 5) if linear else domain_net()).to(x.device)
    sample_weight = dom.bincount()[dom].float().rsqrt()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(500):
        ix = torch.multinomial(sample_weight, 128, replacement=True)
        loss = nn.functional.cross_entropy(net(x[ix]), dom[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def domain_profiles(grades, domains, mass):
    """Compute the mean over all balanced half-splits without drawing random halves.

    For each model, the expected squared half-difference (A-B)^2/4 of two
    complementary means equals the unbiased sample variance divided by n.
    Center each item across models first, since only relative grades matter.
    """
    samples = [grades[..., domains == i] for i in range(len(mass))]
    means = torch.stack([s.mean(-1) for s in samples], -1)
    noise = torch.stack(
        [
            (s - s.mean(-2, keepdim=True)).var(-1, unbiased=True).mean(-1) / s.shape[-1]
            if s.shape[-1] > 1
            else s.new_full(s.shape[:-2], 0.25)
            for s in samples
        ],
        -1,
    )
    baseline = (means @ mass).unsqueeze(-1)
    delta = means - baseline
    # Each half computes its own baseline. Independent splits across domains
    # make the noise of a contrast the sum of squared coefficients times noise.
    contrast = torch.eye(len(mass), device=mass.device, dtype=mass.dtype) - mass
    observed = delta.var(-2, unbiased=False)
    signal = observed - noise @ contrast.square().T
    per_domain = (signal / observed.clamp_min(1e-12)).clamp(0, 1)
    shared = (signal.sum(-1) / observed.sum(-1).clamp_min(1e-12)).clamp(0, 1)
    return baseline, delta, per_domain, shared
