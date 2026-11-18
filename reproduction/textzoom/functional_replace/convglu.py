# SPDX-License-Identifier: Apache-2.0
# DWConv and ConvolutionalGLU from Dai Shi, TransNeXt (CVPR 2024).
# Upstream c8a99743b60ac94ac8d2bf66ffe164a440dcfe21, classification/transnext.py.
# See LICENSE-TransNeXt and PROVENANCE.md. Only the standalone FFN is extracted.
import torch
from torch import nn


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv=nn.Conv2d(dim,dim,3,1,1,bias=True,groups=dim)

    def forward(self,x,H,W):
        B,N,C=x.shape
        assert N==H*W
        x=x.transpose(1,2).reshape(B,C,H,W).contiguous()
        return self.dwconv(x).flatten(2).transpose(1,2)


class ConvolutionalGLU(nn.Module):
    def __init__(self,in_features,hidden_features,out_features=None,drop=0.):
        super().__init__()
        out_features=out_features or in_features
        hidden_features=int(2*hidden_features/3)
        self.fc1=nn.Linear(in_features,hidden_features*2)
        self.dwconv=DWConv(hidden_features)
        self.act=nn.GELU()
        self.fc2=nn.Linear(hidden_features,out_features)
        self.drop=nn.Dropout(drop)

    def forward(self,x,H,W):
        x,v=self.fc1(x).chunk(2,dim=-1)
        x=self.act(self.dwconv(x,H,W))*v
        return self.drop(self.fc2(self.drop(x)))


class GridGLU(ConvolutionalGLU):
    """The original ConvBlock supplies its actual MSR grid before its FFN call."""
    spatial_shape=None

    def forward(self,x):
        assert self.spatial_shape is not None,'Missing spatial grid; do not assume sqrt(N)'
        return super().forward(x,*self.spatial_shape)
