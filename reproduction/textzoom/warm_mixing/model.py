"""Gradually switch a single local function to its paper-derived counterpart."""
import torch
from torch import nn
from reproduction.textzoom.functional_replace.model import NeckRecognizer as FFN
from reproduction.textzoom.local_mixer.model import InceptionDWConv2d
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class Transition(nn.Module):
    def __init__(self, original, candidate):
        super().__init__()
        self.original,self.candidate=original,candidate
        self.register_buffer('blend',torch.zeros(()))

    def forward(self,x):
        alternate=self.candidate(x)
        if self.training and float(self.blend)<1:
            original=self.original(x)
            return torch.lerp(original,alternate.to(original.dtype),self.blend.to(original.dtype))
        return alternate


class WarmMixRecognizer(Base):
    def __init__(self,base,mode,seed):
        block=base.encoder.stages[0].blocks[0]
        if mode=='convglu':
            original=block.mlp
            super().__init__(base,'baseline',seed)
            prepared=FFN(base,'convglu',seed)
            prepared.handle.remove()
            block.mlp=Transition(original,block.mlp)
            block.register_forward_pre_hook(self.record_grid)
        else:
            assert mode=='inception'
            super().__init__(base,'baseline',seed)
            original=block.mixer[0]
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed+119)
                candidate=InceptionDWConv2d(original.in_channels)
            block.mixer[0]=Transition(original,candidate)
        self.target=mode

    @property
    def replacement(self):
        block=self.base.encoder.stages[0].blocks[0]
        return block.mlp if self.target=='convglu' else block.mixer[0]

    def record_grid(self,module,args):
        self.replacement.candidate.spatial_shape=tuple(args[0].shape[-2:])
