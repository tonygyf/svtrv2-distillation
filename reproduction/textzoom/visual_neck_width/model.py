"""SAFM-64 geometry-only adaptation: retain height at every pooling level."""
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.textzoom.visual_neck.model import SAFM, VisualNeck, NeckRecognizer as OriginalRecognizer


class HeightPreservingSAFM(SAFM):
    def forward(self, x):
        h,w = x.shape[-2:]
        outputs = []
        for level,(part,conv) in enumerate(zip(x.chunk(4,dim=1),self.filters)):
            size = (h,max(1,w//2**level))
            value = conv(F.adaptive_max_pool2d(part,size)) if level else conv(part)
            outputs.append(F.interpolate(value,size=(h,w),mode='nearest') if level else value)
        return F.gelu(self.aggregate(torch.cat(outputs,dim=1)))*x


class NeckRecognizer(OriginalRecognizer):
    def __init__(self,base,mode,seed):
        nn.Module.__init__(self)
        assert mode == 'safm'
        self.base = base
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+170017)
            self.neck = VisualNeck(mode,hidden=64)
            # Match every old SAFM-64 initial weight; change only the pooling operation.
            spatial = HeightPreservingSAFM(64)
            spatial.load_state_dict(self.neck.spatial.state_dict())
            self.neck.spatial = spatial
