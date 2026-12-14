"""Read each sequence at its last valid position in a causal backbone."""

import torch
import torch.nn as nn

from .block import Block, RMSNorm
from .config import Step2Config


class TSClassifier(nn.Module):
    def __init__(self, cfg: Step2Config, channels, classes, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(channels, cfg.d_model, bias=False)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_blocks))
        self.norm_f = RMSNorm(cfg.d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(cfg.d_model, classes)

    def forward(self, x, lengths):
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm_f(h)
        rows = torch.arange(x.shape[0], device=x.device)
        pooled = h[rows, lengths.to(x.device) - 1]
        return self.head(self.dropout(pooled))
