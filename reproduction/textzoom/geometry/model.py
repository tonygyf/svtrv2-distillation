"""LR-only residual image restoration, with optional paired training supervision."""
import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self,channels):
        super().__init__();self.body=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1),nn.GELU(),nn.Conv2d(channels,channels,3,padding=1))
    def forward(self,x):return x+.1*self.body(x)

class LRRestorer(nn.Module):
    def __init__(self,channels=32,blocks=4):
        super().__init__();self.stem=nn.Conv2d(3,channels,3,padding=1);self.blocks=nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)]);self.head=nn.Conv2d(channels,3,3,padding=1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):return (x+self.head(self.blocks(F.gelu(self.stem(x))))).clamp(-1,1)

class GeometryRecognizer(nn.Module):
    def __init__(self,recognizer,restore=False):
        super().__init__();self.recognizer=recognizer;self.restorer=LRRestorer() if restore else nn.Identity()
    def forward(self,lr,return_image=False):
        restored=self.restorer(lr);logits=self.recognizer(restored)
        return (logits,restored) if return_image else logits

@torch.no_grad()
def aligned_target(lr,hr,radius=2):
    """Training-only integer translation selected from blurred input pairs, not predictions."""
    if lr.shape!=hr.shape:raise ValueError('Paired spatial shapes required')
    smooth=lambda x:F.avg_pool2d(x.float().mean(1,keepdim=True),5,1,2)
    left=smooth(lr)[:,:,radius:-radius,radius:-radius]
    left=(left-left.mean((2,3),keepdim=True))/left.std((2,3),keepdim=True).clamp_min(.02)
    right=smooth(hr);h,w=lr.shape[-2:];scores=[];offsets=[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            patch=right[:,:,radius+dy:h-radius+dy,radius+dx:w-radius+dx]
            patch=(patch-patch.mean((2,3),keepdim=True))/patch.std((2,3),keepdim=True).clamp_min(.02)
            scores.append((left-patch).square().mean((1,2,3))+1e-6*(dx*dx+dy*dy));offsets.append((dy,dx))
    chosen=torch.stack(scores,1).argmin(1);target=torch.empty_like(hr[:,:,radius:-radius,radius:-radius])
    for i,(dy,dx) in enumerate(offsets):
        select=chosen==i
        if select.any():target[select]=hr[select,:,radius+dy:h-radius+dy,radius+dx:w-radius+dx]
    return target

@torch.no_grad()
def synthetic_lr(hr,generator):
    result=hr.clone();b,c,h,w=hr.shape
    factors=torch.randint(3,(b,),generator=generator,device=hr.device)
    for index,factor in enumerate([.4,.5,.67]):
        ids=factors==index
        if ids.any():
            small=F.interpolate(hr[ids],size=(max(4,round(h*factor)),max(4,round(w*factor))),mode='bicubic',align_corners=False)
            restored=F.interpolate(small,size=(h,w),mode='bicubic',align_corners=False)
            blurred=F.avg_pool2d(F.pad(restored,(1,1,1,1),mode='replicate'),3,stride=1)
            result[ids]=blurred
    noise=torch.randn(result.shape,device=result.device,generator=generator,dtype=result.dtype)*.01
    return (result+noise).clamp(-1,1)

def reconstruction_loss(restored,target,radius=2):
    return ((restored.float()[:,:,radius:-radius,radius:-radius]-target.float()).square()+1e-6).sqrt().mean((1,2,3))
