"""Width-only follow-up; reuse the frozen 64-channel Neck implementation."""
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import VisualNeck, NeckRecognizer as OriginalRecognizer


class NeckRecognizer(OriginalRecognizer):
    def __init__(self, base, mode, seed):
        nn.Module.__init__(self)
        self.base = base
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+170017)
            self.neck = VisualNeck(mode, channels=256, hidden=128)
