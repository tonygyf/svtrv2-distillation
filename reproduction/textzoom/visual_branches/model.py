"""Independent paper-inspired OCR adaptations, not author-model reproductions.

FreqFusion: TPAMI2024, arXiv:2408.12879, spatial low/high-pass filtering.
CAM: PR2024, arXiv:2402.13643, canonical glyph supervision and aligned fusion.
No third-party unlicensed source is copied into this file.
"""
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.textzoom.visual_neck.model import ChannelNorm


def normalized_grid(batch, height, width, device):
    y=(torch.arange(height,device=device,dtype=torch.float32)+.5)*2/height-1
    x=(torch.arange(width,device=device,dtype=torch.float32)+.5)*2/width-1
    yy,xx=torch.meshgrid(y,x,indexing='ij')
    return torch.stack([xx,yy],-1)[None].expand(batch,-1,-1,-1)


def resample(x,offset):
    b,_,h,w=x.shape
    scale=offset.new_tensor([2/w,2/h])[None,:,None,None]
    grid=normalized_grid(b,h,w,x.device)+(offset.float()*scale).permute(0,2,3,1)
    return F.grid_sample(x.float(),grid,mode='bilinear',padding_mode='border',align_corners=False).to(x.dtype)


def local_filter(x,log_weights,kernel):
    b,c,h,w=x.shape
    neighbors=F.unfold(F.pad(x.float(),[kernel//2]*4,mode='replicate'),kernel_size=kernel).reshape(b,c,kernel*kernel,h,w)
    weights=log_weights.float().softmax(1)
    return (neighbors*weights[:,None]).sum(2).to(x.dtype)


class FrequencyNeck(nn.Module):
    def __init__(self,adaptive):
        super().__init__();self.adaptive=adaptive
        self.shallow=nn.Conv2d(128,64,1);self.deep=nn.Conv2d(256,64,1)
        self.norm=ChannelNorm(64)
        self.mix=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GELU())
        if adaptive:
            self.lowpass=nn.Conv2d(64,25,3,padding=1)
            self.highpass=nn.Conv2d(64,9,3,padding=1)
            self.offset=nn.Conv2d(64,2,3,padding=1)
            nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        self.output=nn.Conv2d(64,256,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,deep,shallow):
        hi=self.shallow(shallow)
        lo=F.interpolate(self.deep(deep),size=hi.shape[-2:],mode='bilinear',align_corners=False)
        context=self.mix(self.norm(hi+lo))
        if self.adaptive:
            smooth=local_filter(lo,self.lowpass(context),5)
            detail=hi-local_filter(hi,self.highpass(context),3)
            fused=hi+detail+resample(smooth,self.offset(context).tanh())
        else:fused=hi+lo+context
        fused=F.adaptive_avg_pool2d(fused,deep.shape[-2:])
        return deep+self.output(fused)


class GlyphNeck(nn.Module):
    def __init__(self,classes,fuse):
        super().__init__();self.fuse=fuse
        self.project=nn.Conv2d(256,64,1)
        self.up=nn.Sequential(nn.Conv2d(64,64,3,padding=1,groups=64),nn.Conv2d(64,32,1),nn.GELU(),
            nn.Conv2d(32,32,3,padding=1,groups=32),nn.Conv2d(32,32,1),nn.GELU())
        self.classifier=nn.Conv2d(32,classes,1)
        if fuse:
            self.down=nn.Conv2d(32,64,3,padding=1)
            self.offset=nn.Sequential(nn.Conv2d(128,128,3,padding=1,groups=128),nn.GELU(),nn.Conv2d(128,2,1))
            nn.init.zeros_(self.offset[-1].weight);nn.init.zeros_(self.offset[-1].bias)
            self.query=nn.Conv2d(64,64,1);self.key=nn.Conv2d(64,64,1);self.value=nn.Conv2d(64,64,1)
            self.output=nn.Conv2d(64,256,1)
            nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        self.glyph_logits=None

    def forward(self,x):
        visual=self.project(x);h,w=x.shape[-2:]
        canonical=self.up(F.interpolate(visual,size=(32,w*4),mode='bilinear',align_corners=False))
        if self.training:self.glyph_logits=self.classifier(canonical)
        if not self.fuse:return x
        canonical=self.down(F.adaptive_avg_pool2d(canonical,(h,w)))+visual
        aligned=resample(visual,self.offset(torch.cat([visual,canonical],dim=1)).tanh())
        b,c,h,w=visual.shape
        def heads(z):return z.flatten(2).transpose(1,2).reshape(b,h*w,4,c//4).transpose(1,2)
        fused=F.scaled_dot_product_attention(heads(self.query(canonical)),heads(self.key(aligned)),heads(self.value(aligned)),dropout_p=0.)
        fused=fused.transpose(1,2).reshape(b,h*w,c).transpose(1,2).reshape(b,c,h,w)
        return x+self.output(fused+canonical)


class BranchRecognizer(nn.Module):
    def __init__(self,base,mode,seed):
        super().__init__();self.base=base;self.mode=mode;self.shallow=None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+170017)
            self.neck=FrequencyNeck(mode=='freq') if mode in ('freq','fusion') else GlyphNeck(base.decoder.ctc_decoder.fc.out_features,mode=='glyph')
        if mode in ('freq','fusion'):
            self.handle=base.encoder.stages[0].register_forward_hook(self.capture)

    def capture(self,module,args,output):self.shallow=output[0]

    def no_weight_decay(self):return self.base.no_weight_decay()

    def forward(self,x,data=None):
        if self.mode=='glyph_aux' and not self.training:return self.base(x,data=data)
        if self.base.use_transform:x=self.base.transform(x)
        feature=self.base.encoder(x)
        if self.mode in ('freq','fusion'):
            shallow=self.shallow;self.shallow=None;feature=self.neck(feature,shallow)
        else:feature=self.neck(feature)
        return self.base.decoder(feature,data=data)
