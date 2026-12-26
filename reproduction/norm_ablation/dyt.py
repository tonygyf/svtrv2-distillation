"""Dynamic Tanh (DyT, CVPR 2025) as a drop-in replacement for nn.LayerNorm.

y = gamma * tanh(alpha * x) + beta

Shape-compatible with nn.LayerNorm(elementwise_affine=True): the swap keeps
`weight`/`bias` so state_dict keys stay the same and only the normalization
statistics disappear (no mean/var reduction). Used by the cross-structure
norm ablation: same slot swap SMTR validated on smtr_decoder normkv1.
"""
import torch
from torch import nn


class DyT(nn.Module):

    def __init__(self, normalized_shape, alpha_init=.9, eps=None):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        self.alpha = nn.Parameter(torch.tensor([alpha_init], dtype=torch.float32))
        # eps kept only for interface parity; DyT has no variance reduction.

    def forward(self, x):
        return self.weight * torch.tanh(self.alpha * x) + self.bias

    def extra_repr(self):
        return f'{self.normalized_shape}, alpha_init={self.alpha.item():.2f}'
