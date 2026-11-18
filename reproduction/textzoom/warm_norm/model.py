"""Adapt one pretrained LayerNorm gradually to the CVPR 2025 Dynamic Tanh."""
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class GradualDyT(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.shape, self.eps = norm.normalized_shape, norm.eps
        self.weight, self.bias = norm.weight, norm.bias
        self.alpha = nn.Parameter(torch.tensor(.5))
        self.register_buffer('blend',torch.zeros(()))

    def forward(self, x):
        dyt = torch.tanh(self.alpha*x)*self.weight+self.bias
        if self.training and float(self.blend)<1:
            original=F.layer_norm(x,self.shape,self.weight,self.bias,self.eps)
            return torch.lerp(original,dyt.to(original.dtype),self.blend.to(original.dtype))
        return dyt


class WarmNormRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base,'baseline',seed)
        assert mode=='dyt'
        block=self.base.encoder.stages[0].blocks[0]
        block.norm1=GradualDyT(block.norm1)

    @property
    def replacement(self):
        return self.base.encoder.stages[0].blocks[0].norm1
