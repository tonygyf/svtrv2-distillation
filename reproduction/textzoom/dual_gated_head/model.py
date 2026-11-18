"""Gated five-position residual in the shared RCTC head."""
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class GatedMix(nn.Module):
    def __init__(self, channels):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.mix = nn.Conv1d(channels, channels, 5, padding=2, groups=channels, bias=False)
            self.gate = nn.Linear(channels, channels)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        residual = self.mix(x.transpose(1,2)).transpose(1,2)
        return x + self.gate(x).sigmoid() * residual


class GatedHeadRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base,'baseline',seed)
        assert mode=='gated'
        head=base.decoder.ctc_decoder
        head.fc=nn.Sequential(GatedMix(head.fc.in_features),head.fc)

    @property
    def replacement(self):
        return self.base.decoder.ctc_decoder.fc[0]
