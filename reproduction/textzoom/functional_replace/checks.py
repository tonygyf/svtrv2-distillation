"""Parity with the standalone author module and one-point weight changes only."""
import ast
import json
from pathlib import Path
import torch
from torch import nn
from reproduction.common import ROOT
from reproduction.textzoom.aligned.components import official_components
from .model import NeckRecognizer
from .convglu import ConvolutionalGLU


def main():
    torch.set_num_threads(2)
    source=ROOT/'reproduction/research/module-replacement-20261117/TransNeXt/classification/transnext.py'
    tree=ast.parse(source.read_text())
    nodes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name in ('DWConv','ConvolutionalGLU')]
    scope={'torch':torch,'nn':nn}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),scope)
    actual=ConvolutionalGLU(64,256)
    expected=scope['ConvolutionalGLU'](64,256)
    expected.load_state_dict(actual.state_dict(),strict=True)
    x=torch.randn(2,8*32,64,requires_grad=True)
    torch.testing.assert_close(actual(x,8,32),expected(x,8,32),rtol=0,atol=0)
    ga=torch.autograd.grad(actual(x,8,32).square().mean(),x)[0]
    gb=torch.autograd.grad(expected(x,8,32).square().mean(),x)[0]
    torch.testing.assert_close(ga,gb,rtol=0,atol=0)
    rows=[]
    for mode in ('reset','convglu'):
        base,_,_,_=official_components()
        before={k:v.clone() for k,v in base.state_dict().items()}
        rng=torch.get_rng_state().clone()
        model=NeckRecognizer(base,mode,42).eval()
        assert torch.equal(rng,torch.get_rng_state())
        target='encoder.stages.0.blocks.0.mlp.'
        assert all(torch.equal(v,before[k]) for k,v in base.state_dict().items() if not k.startswith(target))
        for h,w in [(64,64),(48,96),(40,112),(32,128),(32,384)]:
            with torch.no_grad():out=model(torch.randn(1,3,h,w))
            assert out.shape[1]==w//4 and torch.isfinite(out).all()
            if mode=='convglu':assert model.replacement.spatial_shape is None
        out=model(torch.randn(2,3,32,128))
        grads=torch.autograd.grad(out.square().mean(),tuple(model.replacement.parameters()))
        assert all(torch.isfinite(g).all() for g in grads) and sum(g.abs().sum() for g in grads)>0
        rows.append(dict(mode=mode,replacement_parameters=sum(p.numel() for p in model.replacement.parameters())))
    print(json.dumps(dict(author_output_and_input_gradient_exact=True,non_target_weights_exact=True,
         rng_preserved=True,msr_time_axes_preserved=True,gradients_finite=True,rows=rows)))


if __name__=='__main__':main()
