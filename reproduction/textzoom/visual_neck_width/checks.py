"""Parameter, initialization, pooling geometry and active-gradient checks."""
import json
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.textzoom.visual_neck.model import NeckRecognizer as OriginalRecognizer
from .model import NeckRecognizer


def main():
    torch.set_num_threads(2)
    before = torch.get_rng_state().clone()
    model = NeckRecognizer(nn.Identity(),'safm',42)
    assert torch.equal(before,torch.get_rng_state())
    old = OriginalRecognizer(nn.Identity(),'safm',42)
    assert all(torch.equal(v,old.neck.state_dict()[k]) for k,v in model.neck.state_dict().items())
    count=sum(p.numel() for p in model.neck.parameters())
    assert count==120256
    shapes=[(8,16),(6,24),(5,28),(4,32),(4,96),(1,1)]
    pool=F.adaptive_max_pool2d
    for h,w in shapes:
        x=torch.randn(2,256,h,w)
        with patch('torch.nn.functional.adaptive_max_pool2d',wraps=pool) as spy:
            y=model.neck(x)
        assert torch.equal(y,x)
        assert [call.args[1] for call in spy.call_args_list]==[(h,max(1,w//2**level)) for level in (1,2,3)]
    opt=torch.optim.SGD(model.neck.parameters(),lr=.01)
    for _ in range(3):
        opt.zero_grad()
        model.neck(torch.randn(2,256,4,32)).square().mean().backward()
        opt.step()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.neck.parameters())
    assert model.neck.spatial.aggregate.weight.grad.abs().sum()>0
    print(json.dumps(dict(parameters=count,initial_weights_match_old_exact=True,initial_identity_exact=True,pooling_height_preserved=True,cpu_rng_preserved=True,finite_active_gradients=True,shapes=shapes)))

if __name__=='__main__':main()
