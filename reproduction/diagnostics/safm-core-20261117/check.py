import ast,json,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from reproduction.textzoom.visual_neck.model import SAFM,ChannelNorm
p=Path(__file__).parent
source=(p/'upstream_safmn.py').read_text()
tree=ast.parse(source)
nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('LayerNorm','CCM','SAFM','AttBlock')]
scope={'torch':torch,'nn':nn,'F':F}
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p/'upstream_safmn.py'),'exec'),scope)
torch.set_num_threads(2);torch.manual_seed(42)
a=SAFM(64);b=scope['SAFM'](64)
b.mfr.load_state_dict(a.filters.state_dict());b.aggr.load_state_dict(a.aggregate.state_dict())
maximum=0.
for h,w in [(8,16),(8,32),(16,64)]:
 x=torch.randn(2,64,h,w,requires_grad=True);y=x.detach().clone().requires_grad_()
 oa,ob=a(x),b(y);torch.testing.assert_close(oa,ob,rtol=1e-6,atol=1e-6)
 ga,gb=torch.autograd.grad(oa.square().mean(),x)[0],torch.autograd.grad(ob.square().mean(),y)[0]
 torch.testing.assert_close(ga,gb,rtol=1e-6,atol=1e-6);maximum=max(maximum,float((oa-ob).detach().abs().max()))
x=torch.randn(2,64,8,32);torch.testing.assert_close(ChannelNorm(64)(x),scope['LayerNorm'](64)(x),rtol=2e-6,atol=2e-6)
try:
 b(torch.randn(1,64,4,32))
except RuntimeError:
 thin_requires_clamp=True
else:
 thin_requires_clamp=False
assert thin_requires_clamp
row=dict(upstream_commit='1a412066e927da640bc7e2a53ea60f9ffc134241',upstream_sha256=hashlib.sha256(source.encode()).hexdigest(),core_output_max_abs_error=maximum,core_input_gradients_match=True,channel_norm_close=True,thin_height_requires_clamp=True,scope='SAFM core only; not complete SAFMN training reproduction')
(p/'result.json').write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row))
