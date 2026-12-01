"""MPNet with low-rank attention updates and validation-trained residual routing."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from coldstart.distilled_text import BACKBONE, REVISION, batch_ids
from .set_encoder import pair_rank


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16.0, dropout=0.1):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.dropout = nn.Dropout(dropout)
        self.multiplier = alpha / rank

    def forward(self, x):
        return self.base(x) + self.multiplier * self.B(self.A(self.dropout(x)))


class DistilledResidualRouter(nn.Module):
    def __init__(self, adapt=True):
        super().__init__()
        from transformers import AutoModel

        self.mpnet = AutoModel.from_pretrained(BACKBONE, revision=REVISION, local_files_only=True)
        self.mpnet.requires_grad_(False)
        if adapt:
            for layer in self.mpnet.encoder.layer[8:]:
                for key in ("q", "k", "v", "o"):
                    attn = layer.attention.attn
                    setattr(attn, key, LoRALinear(getattr(attn, key)))
        self.pooler = nn.Linear(768, 1)
        self.shared = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.15))
        self.skill_head = nn.Linear(256, 32)
        self.difficulty_head = nn.Linear(256, 1)
        self.aux_teacher_head = nn.Linear(256, 24)
        self.domain_head = nn.Linear(256, 5)
        self.latents = nn.Linear(32, 62, bias=False)

    def layers(self, h, mask, layers):
        bias = self.mpnet.encoder.compute_position_bias(h[:1]).to(h.dtype)
        additive = (~mask[:, None, None, :]).to(h.dtype) * torch.finfo(h.dtype).min
        for block in layers:
            h = block(h, additive, position_bias=bias)[0]
        return h

    def prefix(self, ids, mask):
        h = self.mpnet.embeddings(input_ids=ids).to(torch.bfloat16)
        return self.layers(h, mask, self.mpnet.encoder.layer[:8])

    def suffix(self, h, mask):
        return self.layers(h, mask, self.mpnet.encoder.layer[8:])

    def readout(self, h, mask):
        weights = self.pooler(h).squeeze(-1).float().masked_fill(~mask, -torch.inf).softmax(-1)
        pooled = (weights[:, None] @ h).squeeze(1)
        shared = self.shared(pooled)
        skill = self.skill_head(shared).tanh()
        return (
            pooled,
            skill,
            self.latents(skill),
            self.difficulty_head(shared),
            self.aux_teacher_head(shared),
            self.domain_head(shared),
        )

    def forward(self, ids, mask):
        return self.readout(self.suffix(self.prefix(ids, mask), mask), mask)

    def trainable_state(self):
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}


def distillation_loss(outputs, y, domain, base_rates, target, auxiliary):
    _, _, relative, bias, aux, membership = outputs
    relative = relative.float()
    logits = base_rates[domain] + relative - relative.mean(1, keepdim=True) + bias.float()
    kl = F.kl_div((logits / 2).log_softmax(1), target, reduction="batchmean")
    return (
        F.binary_cross_entropy_with_logits(logits, y)
        + 0.9 * pair_rank(logits.T, y.T, base_rates.sigmoid().mean(0))
        + 2 * kl
        + 0.35 * F.smooth_l1_loss(aux.float(), auxiliary)
        + 0.15 * F.cross_entropy(membership.float(), domain)
    )


@torch.inference_mode()
def encode_text(net, tokens, pad, batch=64):
    net.eval()
    pooled = np.empty((len(tokens), 768), np.float32)
    skills = np.empty((len(tokens), 32), np.float32)
    order = np.argsort([len(t) for t in tokens])
    for j in range(0, len(order), batch):
        ix = order[j : j + batch]
        data = batch_ids(tokens, ix, pad, "cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h, q, *_ = net(data["input_ids"], data["attention_mask"].bool())
        pooled[ix], skills[ix] = h.float().cpu().numpy(), q.float().cpu().numpy()
    return pooled, skills


def zscore(scores):
    return (scores - scores.mean(0)) / scores.std(0, unbiased=False).clamp_min(1e-6)


class ConfidenceGateMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, cpu, neural, std, dom):
        base, dl = zscore(cpu), zscore(neural)
        probability = base.softmax(0)
        top = base.topk(2, dim=0).values
        signals = torch.stack(
            (
                top[0] - top[1],
                -(probability * probability.clamp_min(1e-8).log()).sum(0),
                std.mean(0),
                std.amax(0),
                (cpu.argmax(0) == neural.argmax(0)).float(),
            ),
            1,
        )
        weight = 1.5 * self.layers(torch.cat((signals, dom.softmax(-1)), -1)).T.sigmoid()
        return base + weight * dl
