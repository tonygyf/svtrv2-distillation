# SPDX-License-Identifier: Apache-2.0
# SAFM and CCM adapted from sunny2109/SAFMN, ICCV 2023.
# Pinned upstream: 1a412066e927da640bc7e2a53ea60f9ffc134241
# See THIRD_PARTY.md for provenance, license and adaptation boundaries.
import torch
from torch import nn
from torch.nn import functional as F


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var = (x-mean).square().mean(1, keepdim=True)
        return (x-mean)*torch.rsqrt(var+1e-6)*self.weight[:, None, None]+self.bias[:, None, None]


class SAFM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        assert channels % 4 == 0
        self.filters = nn.ModuleList([nn.Conv2d(channels//4, channels//4, 3, padding=1, groups=channels//4) for _ in range(4)])
        self.aggregate = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        outputs = []
        for level, (part, conv) in enumerate(zip(x.chunk(4, dim=1), self.filters)):
            # OCR maps may have height < 8, unlike the original SR features.
            size = (max(1, h//2**level), max(1, w//2**level))
            value = conv(F.adaptive_max_pool2d(part, size)) if level else conv(part)
            outputs.append(F.interpolate(value, size=(h,w), mode='nearest') if level else value)
        return F.gelu(self.aggregate(torch.cat(outputs, dim=1)))*x


class VisualNeck(nn.Module):
    def __init__(self, mode, channels=256, hidden=64):
        super().__init__()
        assert mode in ('plain', 'safm')
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.norm1 = ChannelNorm(hidden)
        self.spatial = SAFM(hidden) if mode == 'safm' else nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1), nn.GELU())
        self.norm2 = ChannelNorm(hidden)
        self.channel = nn.Sequential(nn.Conv2d(hidden, hidden*2, 3, padding=1), nn.GELU(), nn.Conv2d(hidden*2, hidden, 1))
        self.expand = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        y = self.reduce(x)
        y = y+self.spatial(self.norm1(y))
        y = y+self.channel(self.norm2(y))
        return x+self.expand(y)


class NeckRecognizer(nn.Module):
    def __init__(self, base, mode, seed):
        super().__init__()
        self.base = base
        # Preserve the recognizer's sampling RNG and pretrained initialization.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+170017)
            self.neck = nn.Identity() if mode == 'baseline' else VisualNeck(mode)

    def no_weight_decay(self):
        return self.base.no_weight_decay()

    def forward(self, x, data=None):
        if self.base.use_transform:
            x = self.base.transform(x)
        x = self.neck(self.base.encoder(x))
        return self.base.decoder(x, data=data)
