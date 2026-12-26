"""Frozen, deterministic interventions for first-week mechanism checks."""
import io
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def darken(image,k,seed):
    """dark-v1: inverse sRGB, exposure 1/k, shot/read noise, sRGB, JPEG."""
    rng=np.random.default_rng(seed)
    x=np.asarray(image.convert('RGB'),dtype=np.float32)/255
    x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    x=np.clip(rng.poisson(x/k*4096)/4096+rng.normal(0,1/1024,x.shape),0,1)
    x=np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    buf=io.BytesIO()
    Image.fromarray(np.rint(255*x).astype(np.uint8)).save(buf,'JPEG',quality=90)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


class SANorm(nn.Module):
    def __init__(self,original,init_tau=.01,learnable=False):
        super().__init__()
        self.ln=original
        bias=torch.log(torch.expm1(torch.tensor(init_tau)))
        self.bias=nn.Parameter(bias,requires_grad=learnable)
        self.weight=nn.Parameter(torch.zeros(2),requires_grad=learnable)

    def forward(self,x,brightness):
        value=x.float()
        var,mean=torch.var_mean(value,dim=-1,unbiased=False,keepdim=True)
        # One luminance per image, broadcast over its spatial tokens.
        brightness=brightness.reshape(-1,*([1]*(x.ndim-1)))
        tau=F.softplus(self.bias+self.weight[0]*torch.log(var.clamp_min(1e-12))*.5+self.weight[1]*brightness)
        out=(value-mean)*torch.rsqrt(var+self.ln.eps+tau.square())
        return (out*self.ln.weight+self.ln.bias).to(x.dtype)


class SaturatedPatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_value=nn.Parameter(torch.zeros(1,3,1,1))

    def forward(self,image,saturated):
        return torch.where(saturated,self.mask_value.to(image.dtype),image)


def ctc_locations(logp,target,blank=0):
    """Viterbi forced alignment. Return normalized x for each target occurrence."""
    if not target:
        return []
    target=np.asarray(target,dtype=int)
    steps=len(logp)
    if len(target)+int(np.sum(target[1:]==target[:-1]))>steps:
        return None
    symbols=np.full(2*len(target)+1,blank)
    symbols[1::2]=target
    eligible=np.zeros(len(symbols),dtype=bool)
    eligible[2:]=(symbols[2:]!=blank)&(symbols[2:]!=symbols[:-2])
    prev=np.full(len(symbols),-np.inf)
    prev[:2]=logp[0,symbols[:2]]
    back=np.zeros((steps,len(symbols)),dtype=np.int8)
    for t in range(1,steps):
        advance=np.r_[-np.inf,prev[:-1]]
        skip=np.r_[[-np.inf]*2,prev[:-2]]
        choices=np.stack([prev,advance,np.where(eligible,skip,-np.inf)])
        back[t]=choices.argmax(0)
        prev=choices.max(0)+logp[t,symbols]
    state=len(symbols)-(1 if prev[-1]>=prev[-2] else 2)
    times=[[] for _ in target]
    for t in reversed(range(steps)):
        if state%2:
            times[state//2].append(t)
        state-=back[t,state]
    return [(np.mean(ts)+.5)/steps for ts in times]


if __name__=='__main__':
    x=torch.randn(2,6,8,requires_grad=True)
    norm=SANorm(nn.LayerNorm(8),learnable=True)
    norm(x,torch.tensor([.1,.8])).square().mean().backward()
    assert norm.weight.grad.abs().sum()>0
    image=torch.randn(1,3,16,16)
    mask=SaturatedPatch()
    saturated=image[:,0:1]>0
    out=mask(image,saturated)
    assert torch.equal(out.masked_select(~saturated),image.masked_select(~saturated))
    out.sum().backward()
    assert mask.mask_value.grad.abs().min()>0
    z=torch.randn(2,4,8,requires_grad=True)
    q=torch.nn.Linear(8,8)
    bias=torch.zeros(2,1,4); bias[:,:,-1]=-torch.inf
    baseline=(z@z.transpose(-1,-2)).softmax(-1)@z
    masked=(q(z)@z.transpose(-1,-2)+bias).softmax(-1)@z
    loss=F.mse_loss(masked,baseline.detach())
    loss.backward()
    assert torch.isfinite(q.weight.grad).all() and q.weight.grad.abs().sum()>0
    probs=np.eye(3)[[1,0,1,2]]
    assert len(ctc_locations(np.log(probs+1e-9),[1,1,2]))==3
    assert ctc_locations(np.log(probs[:2]+1e-9),[1,1]) is None
    print('CPU gradient, mask, consistency and CTC alignment checks passed.')
