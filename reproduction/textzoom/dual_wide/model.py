"""Increase horizontal sampling before the pretrained encoder."""
from torch.nn import functional as F
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class WideRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base, 'baseline', seed)
        assert mode == 'wide'

    @property
    def replacement(self):
        return self.base.decoder.ctc_decoder.fc

    def forward(self, x, data=None):
        height, width = x.shape[-2:]
        width = 4 * round(1.5 * width / 4)
        return super().forward(F.interpolate(x,size=(height,width),mode='bicubic',align_corners=False),data=data)
