"""One-time routing and target checks before the two fixed experiments."""
import json
import torch
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.fused_necks.model import NeckRecognizer as Retained
from .model import NeckRecognizer
from .render import render


def main():
    torch.set_num_threads(2)
    words=['hello','aaa','book'];ids=['train1/check1','train1/check2','train1/check3']
    x,y=render(words,ids,(32,128),42,1);x2,y2=render(words,ids,(32,128),42,1)
    assert torch.equal(x,x2) and torch.equal(y,y2) and y.shape==(3,32)
    assert torch.isfinite(x).all() and (y>=0).all() and (y<=1).all()
    base,_,_,_=official_components();state=torch.get_rng_state().clone();model=NeckRecognizer(base,'boundary',42).eval()
    assert torch.equal(state,torch.get_rng_state())
    other,_,_,_=official_components();reference=Retained(other,'safm_lsk',42).eval()
    for h,w in [(64,64),(48,96),(40,112),(32,128),(32,384)]:
        with torch.no_grad():
            value=torch.randn(1,3,h,w);a,b=model(value),reference(value)
            torch.testing.assert_close(a,b,rtol=0,atol=0);assert a.shape[1]==w//4
    model.compute_boundary=True;opt=torch.optim.SGD(model.boundary_head.parameters(),lr=.01)
    for _ in range(2):
        model.zero_grad(set_to_none=True);model(x)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model.boundary_logits,y)
        loss.backward();opt.step()
    assert sum(float(p.grad.abs().sum()) for p in model.base.encoder.parameters() if p.grad is not None)>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(json.dumps(dict(inference_initial_function_exact=True,msr_shapes_preserved=True,
        train_transcript_render_deterministic=True,instance_boundary_targets_bounded=True,
        boundary_gradient_reaches_encoder=True,finite_gradients=True)))

if __name__=='__main__':main()
