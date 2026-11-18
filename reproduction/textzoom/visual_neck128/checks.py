"""CPU interface checks; no training budget or GPU reservation required."""
import json
import torch
from torch import nn
from .model import NeckRecognizer
from reproduction.textzoom.visual_neck.model import VisualNeck


def main():
    torch.set_num_threads(2)
    plain, safm = (VisualNeck(m, hidden=128) for m in ('plain', 'safm'))
    counts = [sum(p.numel() for p in m.parameters()) for m in (plain, safm)]
    assert counts[0] == counts[1]
    state = torch.get_rng_state().clone()
    NeckRecognizer(nn.Identity(), 'safm', 42)
    assert torch.equal(state, torch.get_rng_state())
    shapes = [(8,16), (6,24), (5,28), (4,32), (4,96)]
    for h,w in shapes:
        x = torch.randn(2,256,h,w)
        for model in (plain,safm):
            assert torch.equal(model(x),x)
    for model in (plain,safm):
        opt = torch.optim.SGD(model.parameters(),lr=.01)
        for _ in range(3):
            opt.zero_grad()
            model(torch.randn(2,256,4,32)).square().mean().backward()
            opt.step()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.spatial[0].weight.grad.abs().sum()>0 if isinstance(model.spatial,nn.Sequential) else model.spatial.aggregate.weight.grad.abs().sum()>0
    print(json.dumps(dict(parameters=counts,hidden=128,initial_identity_exact=True,cpu_rng_preserved=True,finite_active_gradients=True,shapes=shapes)))

if __name__ == '__main__':
    main()
