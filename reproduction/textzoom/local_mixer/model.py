"""First local convolution only. InceptionDWConv2d from sail-sg/inceptionnext, Apache-2.0."""
import copy
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base

class InceptionDWConv2d(nn.Module):
    """ Inception depthweise convolution
    """
    def __init__(self, in_channels, square_kernel_size=3, band_kernel_size=11, branch_ratio=0.125):
        super().__init__()
        
        gc = int(in_channels * branch_ratio) # channel numbers of a convolution branch
        self.dwconv_hw = nn.Conv2d(gc, gc, square_kernel_size, padding=square_kernel_size//2, groups=gc)
        self.dwconv_w = nn.Conv2d(gc, gc, kernel_size=(1, band_kernel_size), padding=(0, band_kernel_size//2), groups=gc)
        self.dwconv_h = nn.Conv2d(gc, gc, kernel_size=(band_kernel_size, 1), padding=(band_kernel_size//2, 0), groups=gc)
        self.split_indexes = (in_channels - 3 * gc, gc, gc, gc)
        
    def forward(self, x):
        x_id, x_hw, x_w, x_h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat(
            (x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)), 
            dim=1,
        )

class MixerRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base, 'baseline', seed)
        block = self.base.encoder.stages[0].blocks[0]
        original = block.mixer[0]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 119)
            if mode == 'reset':
                candidate = copy.deepcopy(original)
                candidate.reset_parameters()
            else:
                candidate = InceptionDWConv2d(original.in_channels)
        block.mixer[0] = candidate

    @property
    def replacement(self):
        return self.base.encoder.stages[0].blocks[0].mixer[0]
