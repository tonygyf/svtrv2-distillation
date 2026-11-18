import torch
from torch import nn
from reproduction.textzoom.fused_necks.model import NeckRecognizer as RetainedRecognizer


class NeckRecognizer(RetainedRecognizer):
    def __init__(self,base,mode,seed):
        assert mode in ('boundary','control')
        super().__init__(base,'safm_lsk',seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+180120)
            self.boundary_head=nn.Conv1d(256,1,3,padding=1)
            nn.init.zeros_(self.boundary_head.weight);nn.init.zeros_(self.boundary_head.bias)
        self.compute_boundary=False;self.boundary_logits=None
        self.handle=base.decoder.register_forward_pre_hook(self.capture)

    def capture(self,module,args):
        self.boundary_logits=self.boundary_head(args[0].mean(2)).squeeze(1) if self.compute_boundary else None
