import json
import torch
from torch import nn
from .model import NeckRecognizer
from reproduction.textzoom.visual_next.model import NeckRecognizer as OldRecognizer


def main():
    torch.set_num_threads(2)
    state=torch.get_rng_state().clone()
    a,b=[NeckRecognizer(nn.Identity(),m,42) for m in ('safm_lsk','safm_global')]
    assert torch.equal(state,torch.get_rng_state())
    counts=[sum(p.numel() for p in m.neck.parameters()) for m in (a,b)]
    assert counts==[247046,247046]
    original=OldRecognizer(nn.Identity(),'safm_reverse',42)
    assert all(torch.equal(v,original.neck.state_dict()[k]) for k,v in a.neck[0].state_dict().items())
    assert all(torch.equal(v,b.neck.state_dict()[k]) for k,v in a.neck.state_dict().items())
    for h,w in [(8,16),(6,24),(5,28),(4,32),(4,96),(1,1)]:
        x=torch.randn(2,256,h,w)
        assert torch.equal(a.neck(x),x) and torch.equal(b.neck(x),x)
    for m in (a,b):
        opt=torch.optim.SGD(m.neck.parameters(),lr=.01)
        for _ in range(3):
            opt.zero_grad();m.neck(torch.randn(2,256,4,32)).square().mean().backward();opt.step()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.neck.parameters())
        assert all(p.grad.abs().sum()>0 for p in m.neck.parameters())
    print(json.dumps(dict(parameters=counts,retained_safm_weights_exact=True,spatial_global_initial_weights_exact=True,initial_identity_exact=True,rng_preserved=True,both_modules_active_finite=True)))

if __name__=='__main__':main()
