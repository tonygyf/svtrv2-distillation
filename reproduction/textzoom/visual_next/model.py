"""Same residual Neck shell; independent spatial-selection module."""
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import NeckRecognizer as OriginalRecognizer, VisualNeck
from .lsk import LSKblock, GlobalLSKblock


class NeckRecognizer(OriginalRecognizer):
    def __init__(self,base,mode,seed):
        nn.Module.__init__(self)
        self.base=base
        assert mode in ('lsk','lsk_global','safm_reverse')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+170017)
            self.neck=VisualNeck('safm',hidden=64)
            if mode!='safm_reverse':
                self.neck.spatial=(LSKblock if mode=='lsk' else GlobalLSKblock)(64)
