"""Retain SAFM→LSK; add the existing shallow/deep fusion adaptation."""
import torch
from torch import nn
from reproduction.textzoom.fused_necks.model import NeckRecognizer as RetainedRecognizer
from reproduction.textzoom.visual_branches.model import FrequencyNeck


class CrossScaleNeck(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        self.retained = RetainedRecognizer(nn.Identity(), 'safm_lsk', seed).neck
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 170118)
            self.fusion = FrequencyNeck(adaptive=mode == 'freq')

    def forward(self, deep, shallow):
        return self.fusion(self.retained(deep), shallow)


class NeckRecognizer(nn.Module):
    def __init__(self, base, mode, seed):
        super().__init__()
        assert mode in ('freq', 'plain')
        self.base = base
        self.neck = CrossScaleNeck(mode, seed)
        self.shallow = None
        self.handle = base.encoder.stages[0].register_forward_hook(self.capture)

    def capture(self, module, args, output):
        self.shallow = output[0]

    def no_weight_decay(self):
        return self.base.no_weight_decay()

    def forward(self, x, data=None):
        if self.base.use_transform:
            x = self.base.transform(x)
        try:
            deep = self.base.encoder(x)
            shallow, self.shallow = self.shallow, None
            return self.base.decoder(self.neck(deep, shallow), data=data)
        finally:
            self.shallow = None
