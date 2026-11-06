"""Training-only local HR→LR transport and detached recognition sensitivity targets."""
import torch
import torch.nn.functional as F

def transport(source,index):
    b,c,h,w=source.shape
    if index.shape!=(b,h*w):raise ValueError('One source index per LR grid location required')
    return source.flatten(2).gather(2,index[:,None].expand(-1,c,-1)).reshape_as(source)

@torch.no_grad()
def local_match(query,source,ry=1,rx=2):
    if query.shape!=source.shape or query.ndim!=4:raise ValueError('Matching B,C,H,W grids required')
    b,c,h,w=query.shape;kernel=(2*ry+1,2*rx+1);k=kernel[0]*kernel[1]
    candidates=F.unfold(F.normalize(source.float(),dim=1),kernel,padding=(ry,rx)).reshape(b,c,k,h*w)
    scores=(candidates*F.normalize(query.float(),dim=1).flatten(2)[:,:,None]).sum(1)
    grid=torch.arange(h*w,device=query.device,dtype=torch.float32).reshape(1,1,h,w)
    ids=F.unfold(grid,kernel,padding=(ry,rx)).long().expand(b,-1,-1)
    valid=F.unfold(torch.ones_like(grid),kernel,padding=(ry,rx)).bool()
    dy,dx=torch.meshgrid(torch.arange(-ry,ry+1,device=query.device),torch.arange(-rx,rx+1,device=query.device),indexing='ij')
    # Prefer smaller displacements on exact/near ties, including zero-information features.
    scores=scores.masked_fill(~valid,-torch.inf)-1e-6*(dy.square()+dx.square()).flatten()[None,:,None]
    winner=scores.argmax(1);index=ids.gather(1,winner[:,None]).squeeze(1)
    aligned=transport(source,index)
    center=torch.arange(h*w,device=query.device)[None].expand(b,-1)
    offsets=torch.stack([index//w-center//w,index%w-center%w],-1)
    return aligned,index,offsets

def sensitivity(gradient):
    g=gradient.detach().float().abs();mean=g.flatten(1).mean(1)[:,None,None,None]
    return g/(g+mean+1e-12)

class ResidualProbe(torch.nn.Module):
    def __init__(self,channels=256):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Conv2d(channels,32,3,padding=1),torch.nn.GELU(),torch.nn.Conv2d(32,channels,1))
        torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x)

def raw_logits(decoder,features):
    cache={};hook=decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o))
    try:decoder(features)
    finally:hook.remove()
    return cache['logits']
