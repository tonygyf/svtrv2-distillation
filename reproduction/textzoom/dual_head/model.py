"""Local sequence mixing inside the shared RCTC head."""
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class LocalSequenceMix(nn.Module):
    def __init__(self, channels):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.mix = nn.Conv1d(channels, channels, 3, padding=1, groups=channels, bias=False)
        nn.init.zeros_(self.mix.weight)

    def forward(self, x):
        return x + self.mix(x.transpose(1, 2)).transpose(1, 2)


class LocalHeadRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base, 'baseline', seed)
        assert mode == 'local'
        head = base.decoder.ctc_decoder
        head.fc = nn.Sequential(LocalSequenceMix(head.fc.in_features), head.fc)

    @property
    def replacement(self):
        return self.base.decoder.ctc_decoder.fc[0]
