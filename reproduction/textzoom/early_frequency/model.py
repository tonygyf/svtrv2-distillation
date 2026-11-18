"""Fuse the refined stage0 feature; retain the existing early and final adapters."""
import torch
from torch import nn
from reproduction.textzoom.early_neck.model import EarlyNeck
from reproduction.textzoom.cross_scale.model import NeckRecognizer as CrossScaleRecognizer
from reproduction.textzoom.visual_branches.model import FrequencyNeck


class CombinedNeck(EarlyNeck):
    def __init__(self, seed):
        super().__init__('safm', seed)
        # Keep fusion initialization identical to the previous frequency experiment.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 170118)
            self.fusion = FrequencyNeck(adaptive=True)

    def forward(self, deep, shallow):
        return self.fusion(super().forward(deep), shallow)


class NeckRecognizer(CrossScaleRecognizer):
    def __init__(self, base, mode, seed):
        nn.Module.__init__(self)
        assert mode == 'freq'
        self.base = base
        self.neck = CombinedNeck(seed)
        self.shallow = None
        self.handle = base.encoder.stages[0].register_forward_hook(self.capture)

    def capture(self, module, args, output):
        feature, size = output
        refined = self.neck.early(feature)
        # One tensor feeds both the remaining encoder and the late fusion branch.
        self.shallow = refined
        return refined, size
