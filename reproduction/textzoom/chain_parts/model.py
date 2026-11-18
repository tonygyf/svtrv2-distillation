"""Interleave character slots at the RCTC classifier, or replace one local norm."""
import torch
from torch import nn
from reproduction.textzoom.fused_necks.model import NeckRecognizer as Fused
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class Interleave(nn.Module):
    def __init__(self, channels, learned):
        super().__init__()
        self.delta = nn.Linear(channels, channels, bias=False) if learned else None
        if learned:
            nn.init.zeros_(self.delta.weight)

    def forward(self, features):
        left, right = features[:, :-1], features[:, 1:]
        middle = (left + right) * .5
        if self.delta is not None:
            middle = middle + self.delta(right - left)
        pairs = torch.stack((left, middle), dim=2).flatten(1, 2)
        return torch.cat((pairs, features[:, -1:]), dim=1)


class SlotRecognizer(Fused):
    def __init__(self, base, mode, seed):
        super().__init__(base, 'safm_lsk', seed)
        decoder = self.base.decoder.ctc_decoder
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            decoder.fc = nn.Sequential(Interleave(decoder.fc.in_features, mode == 'learned'), decoder.fc)


class Response(nn.Module):
    def __init__(self, norm, nonlinear):
        super().__init__()
        self.weight, self.bias = norm.weight, norm.bias
        self.alpha = nn.Parameter(torch.tensor(.5)) if nonlinear else None

    def forward(self, x):
        if self.alpha is not None:
            x = torch.tanh(self.alpha * x)
        return self.weight * x + self.bias


class NormRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base, 'baseline', seed)
        block = self.base.encoder.stages[0].blocks[0]
        block.norm1 = Response(block.norm1, mode == 'dyt')

    @property
    def replacement(self):
        return self.base.encoder.stages[0].blocks[0].norm1
