"""Off-control equivalence, thin MSR maps, initialization and nonzero gradients."""
import json
import torch
from reproduction.common import ROOT, seed_everything
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.e3_pilot import save
from .model import NeckRecognizer, VisualNeck


def main():
    torch.set_num_threads(2);seed_everything(42)
    # Only this diagnostic uses deterministic kernels; formal training keeps its original rules.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    base,_,_,_=official_components();base=base.cuda().eval()
    before_cpu=torch.get_rng_state();before_cuda=torch.cuda.get_rng_state()
    model=NeckRecognizer(base,'safm',42).cuda().eval()
    assert torch.equal(before_cpu,torch.get_rng_state()) and torch.equal(before_cuda,torch.cuda.get_rng_state())
    plain=VisualNeck('plain').cuda();safm=model.neck
    counts=[sum(p.numel() for p in n.parameters()) for n in (plain,safm)]
    assert counts==[120256,120256]
    shapes=[]
    with torch.inference_mode():
        for h,w in [(64,64),(48,96),(40,112),(32,128),(32,384)]:
            x=torch.zeros(2,3,h,w,device='cuda');expected=base(x);actual=model(x)
            assert torch.equal(expected,actual),'Zero output projection changed initial logits'
            f=base.encoder(x);assert f.shape[-2:]==(h//8,w//4)
            assert safm(f).shape==plain(f).shape==f.shape
            shapes.append(dict(input=[h,w],feature=list(f.shape),T=expected.shape[1]))
    # Same parameters/input/random paths: wrapper with Identity must have identical gradients.
    model.neck=torch.nn.Identity();base.train();model.train();x=torch.randn(2,3,32,128,device='cuda')
    state=torch.cuda.get_rng_state()
    a=base.encoder(x);ga=torch.autograd.grad(a.square().mean(),tuple(base.encoder.parameters()))
    torch.cuda.set_rng_state(state)
    b=model.neck(base.encoder(x));gb=torch.autograd.grad(b.square().mean(),tuple(base.encoder.parameters()))
    assert torch.equal(a,b) and all(torch.equal(u,v) for u,v in zip(ga,gb))
    # The zero projection intentionally blocks inner-Neck gradients only on the first update.
    # CUDA adaptive-max-pool backward has no deterministic implementation.
    torch.use_deterministic_algorithms(False)
    active=VisualNeck('safm').cuda();opt=torch.optim.SGD(active.parameters(),lr=.01)
    for _ in range(3):
        opt.zero_grad();active(torch.randn(2,256,4,32,device='cuda')).square().mean().backward();opt.step()
    assert active.spatial.aggregate.weight.grad.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in active.parameters() if p.grad is not None)
    save(ROOT/'reproduction/results/textzoom/visual-neck/interface-checks.json',dict(
        parameter_counts=counts,initial_logits_exact=True,rng_preserved=True,identity_encoder_gradient_exact=True,
        gradients_finite=True,inner_neck_gradient_after_three_steps=True,
        identity_check_deterministic=True,safm_cuda_pool_backward_nondeterministic=True,shapes=shapes))
    print(json.dumps(dict(parameter_counts=counts,all_checks_passed=True,shapes=shapes)))

if __name__=='__main__':main()
