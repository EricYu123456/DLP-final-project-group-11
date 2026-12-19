"""Fit a shared stem projection on relative grades of historical models."""

import numpy as np
import torch
from torch import nn

from .stem import double_center


def projection():
    return nn.Sequential(
        nn.Linear(768, 96), nn.GELU(), nn.Dropout(0.2), nn.Linear(96, 4)
    )


@torch.no_grad()
def project(nets, x):
    return np.mean([net(torch.from_numpy(x)).numpy() for net in nets], 0)


def train_projections(x, grades, dom, seeds):
    y = np.empty_like(grades, dtype=float)
    for d in np.unique(dom):
        y[:, dom == d] = double_center(grades[:, dom == d])
    basis = np.linalg.eigh(y @ y.T)[1][:, -4:]
    target = y.T @ basis
    n = len(dom)
    feat = torch.from_numpy(x)
    t = torch.tensor(target, dtype=torch.float32)
    nets = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = projection()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        for _ in range(500):
            idx = torch.randint(n, (128,))
            loss = nn.functional.mse_loss(net(feat[idx]), t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        nets.append(net.eval())
    return nets, target
