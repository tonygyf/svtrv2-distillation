"""Replace only the first local block's FFN; keep all other pretrained weights."""
import copy
import math
import torch
from torch import nn
from reproduction.textzoom.visual_neck.model import NeckRecognizer as BaseRecognizer
from .convglu import GridGLU


class NeckRecognizer(BaseRecognizer):
    def __init__(self,base,mode,seed):
        nn.Module.__init__(self)
        assert mode in ('pretrained','reset','convglu')
        self.base=base
        self.neck=nn.Identity()
        self.mode=mode
        block=base.encoder.stages[0].blocks[0]
        if mode!='pretrained':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed+180018)
                if mode=='reset':
                    module=copy.deepcopy(block.mlp)
                    module.apply(base.encoder._init_weights)
                else:
                    module=GridGLU(block.mlp.fc1.in_features,block.mlp.fc1.out_features)
                    def initialize(m):
                        if isinstance(m,nn.Linear):
                            nn.init.trunc_normal_(m.weight,std=.02)
                            if m.bias is not None:nn.init.zeros_(m.bias)
                        elif isinstance(m,nn.Conv2d):
                            fan_out=m.kernel_size[0]*m.kernel_size[1]*m.out_channels//m.groups
                            nn.init.normal_(m.weight,std=math.sqrt(2./fan_out))
                            if m.bias is not None:nn.init.zeros_(m.bias)
                    module.apply(initialize)
                block.mlp=module
        if mode=='convglu':
            self.handle=block.register_forward_pre_hook(self.capture_grid)

    @property
    def replacement(self):
        return self.base.encoder.stages[0].blocks[0].mlp

    def capture_grid(self,module,args):
        self.replacement.spatial_shape=tuple(args[0].shape[-2:])

    def forward(self,x,data=None):
        try:return super().forward(x,data=data)
        finally:
            if self.mode=='convglu':self.replacement.spatial_shape=None
