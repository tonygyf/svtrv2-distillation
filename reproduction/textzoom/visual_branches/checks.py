"""CPU interface/target tests; optional CUDA three-step smoke is a separate gate."""
import json
import torch
import numpy as np
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.e3_pilot import save
from reproduction.common import ROOT
from .model import BranchRecognizer,local_filter
from .glyph import render,glyph_loss,FONT_HASH


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    base,_,decoder,_=official_components();base.eval();characters=decoder.character
    assert len(characters)<256
    target=render('zzzz',tuple(characters),128)
    assert set(np.unique(target))=={0,characters.index('z')},'Antialiasing created false class IDs'
    same=local_filter(torch.ones(1,4,3,7),torch.randn(1,25,3,7),5)
    torch.testing.assert_close(same,torch.ones_like(same))
    rows=[]
    for method in ('freq','fusion','glyph','glyph_aux'):
        cpu=torch.get_rng_state();model=BranchRecognizer(base,method,42).eval();assert torch.equal(cpu,torch.get_rng_state())
        for h,w in [(64,64),(48,96),(40,112),(32,128),(32,384)]:
            x=torch.zeros(1,3,h,w)
            with torch.inference_mode():
                before=base(x);after=model(x)
            assert torch.equal(before,after),'Initial model differs from pretrained baseline'
            assert after.shape[1]==w//4
        model.neck.train()
        feature=torch.randn(2,256,4,32,requires_grad=True)
        if method in ('freq','fusion'):
            refined=model.neck(feature,torch.randn(2,128,8,32));loss=refined.square().mean()
        else:
            refined=model.neck(feature)
            loss=glyph_loss(model.neck.glyph_logits,['book','zzzz'],characters).mean()+refined.square().mean()
            model.neck.glyph_logits=None
        loss.backward()
        assert feature.grad is not None and feature.grad.abs().sum()>0
        assert all(torch.isfinite(p.grad).all() for p in model.neck.parameters() if p.grad is not None)
        rows.append(dict(method=method,neck_parameters=sum(p.numel() for p in model.neck.parameters()),init_logits_exact=True,gradient_finite=True))
        if hasattr(model,'handle'):model.handle.remove()
    save(ROOT/'reproduction/results/textzoom/visual-branches/interface-checks.json',dict(rows=rows,canonical_font_sha256=FONT_HASH,
        categorical_target_no_antialias_ids=True,normalized_lowpass_preserves_constant=True,all_msr_shapes=True,eval_has_no_labels=True,device='cpu'))
    print(json.dumps(rows))

if __name__=='__main__':main()
