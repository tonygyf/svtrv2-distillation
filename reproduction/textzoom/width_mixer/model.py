"""Replace only RCTC's width attention with a multiscale strip mixer."""
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base
from reproduction.textzoom.warm_mixing.model import Transition


class StripMixer(nn.Module):
    """1D adaptation of the channel-split InceptionNeXt mixer."""
    def __init__(self, channels):
        super().__init__()
        group = channels//4
        self.sizes=(channels-3*group,group,group,group)
        self.filters=nn.ModuleList(nn.Conv1d(group,group,k,padding=k//2,groups=group,bias=False)
                                   for k in (3,7,11))
        self.project=nn.Linear(channels,channels)

    def forward(self,x):
        identity,*bands=x.transpose(1,2).split(self.sizes,dim=1)
        y=torch.cat([identity]+[layer(band) for layer,band in zip(self.filters,bands)],dim=1)
        return self.project(y.transpose(1,2))


class WidthMixerRecognizer(Base):
    def __init__(self,base,mode,seed):
        super().__init__(base,'baseline',seed)
        assert mode=='strip'
        head=base.decoder.ctc_decoder
        width_block=head.w_atten_block
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+5021)
            mixer=StripMixer(head.fc.in_features)
        width_block.attn=Transition(width_block.attn,mixer)

    @property
    def replacement(self):
        return self.base.decoder.ctc_decoder.w_atten_block.attn
