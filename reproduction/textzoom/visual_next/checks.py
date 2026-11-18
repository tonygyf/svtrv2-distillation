import json
import torch
from torch import nn
from .model import NeckRecognizer
from reproduction.textzoom.visual_neck.model import NeckRecognizer as OldRecognizer


def main():
    torch.set_num_threads(2)
    state=torch.get_rng_state().clone()
    models={m:NeckRecognizer(nn.Identity(),m,42) for m in ('lsk','lsk_global','safm_reverse')}
    assert torch.equal(state,torch.get_rng_state())
    a,b=models['lsk'].neck,models['lsk_global'].neck
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    counts={k:sum(p.numel() for p in m.neck.parameters()) for k,m in models.items()}
    assert counts['lsk']==counts['lsk_global']
    original=OldRecognizer(nn.Identity(),'safm',42)
    assert all(torch.equal(v,original.neck.state_dict()[k]) for k,v in models['safm_reverse'].neck.state_dict().items())
    for h,w in [(8,16),(6,24),(5,28),(4,32),(4,96),(1,1)]:
        x=torch.randn(2,256,h,w)
        for m in models.values():assert torch.equal(m.neck(x),x)
    x=torch.randn(2,64,4,32)
    assert not torch.equal(a.spatial(x),b.spatial(x)), 'Spatial/global controls must actually differ'
    for m in models.values():
        opt=torch.optim.SGD(m.neck.parameters(),lr=.01)
        for _ in range(3):
            opt.zero_grad();m.neck(torch.randn(2,256,4,32)).square().mean().backward();opt.step()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.neck.parameters())
        assert all(p.grad.abs().sum()>0 for p in m.neck.spatial.parameters())
    print(json.dumps(dict(parameters=counts,identical_initialization=True,initial_identity_exact=True,rng_preserved=True,gradients_active_finite=True)))

if __name__=='__main__':main()
