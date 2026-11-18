"""Add a residual adapter at stage0's output; retain the final SAFM→LSK."""
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import VisualNeck
from reproduction.textzoom.fused_necks.model import NeckRecognizer as RetainedRecognizer


class EarlyNeck(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        self.retained = RetainedRecognizer(nn.Identity(), 'safm_lsk', seed).neck
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 170119)
            self.early = VisualNeck(mode, channels=128, hidden=64)

    def forward(self, x):
        return self.retained(x)


class NeckRecognizer(RetainedRecognizer):
    def __init__(self, base, mode, seed):
        nn.Module.__init__(self)
        assert mode in ('safm', 'plain')
        self.base = base
        self.neck = EarlyNeck(mode, seed)
        self.handle = self.base.encoder.stages[0].register_forward_hook(self.refine)

    def refine(self, module, args, output):
        feature, size = output
        return self.neck.early(feature), size
