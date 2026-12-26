"""B L0 paired same-device inference with saturated keys masked in the final mixer."""
import argparse
import json
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from infer import image_tensor,load,record,finish
from protocol import OUT,ROOT,digest,stats


def evaluate(device):
    model,_,post=load('svtr',device)
    manifest=OUT/'glare.json'
    items=json.loads(manifest.read_text())['records']
    state={}
    layer,mixer=[(n,m) for n,m in model.encoder.named_modules() if n.endswith('mixer.attn_drop')][-1]
    stage=model.encoder.get_submodule(layer.split('.blocks.')[0])
    def size_hook(module,args):
        state['size']=tuple(int(i) for i in args[1])
    def key_hook(module,args):
        attention=args[0]
        if not state['apply']:
            return
        mask=F.adaptive_avg_pool2d(state['pixels'],state['size']).to(attention.device).flatten(2)>=.5
        assert mask.size(-1)==attention.size(-1)
        state['n']=int(mask.sum())
        state['all']=bool(mask.all())
        if not state['n'] or state['all']:
            return
        masked=attention.masked_fill(mask[:,None],0)
        return (masked/masked.sum(-1,keepdim=True).clamp_min(1e-20),)
    handles=[stage.register_forward_pre_hook(size_hook),mixer.register_forward_pre_hook(key_hook)]
    rows=[]
    for i,r in enumerate(items):
        path=ROOT/r['file']
        assert digest(path)==r['sha256']
        with Image.open(path) as im:
            pic=im.convert('RGB')
        tensor=image_tensor(pic,'svtr',12)[None]
        state['pixels']=torch.from_numpy((np.asarray(pic)>=250).all(2).astype(np.float32))[None,None]
        for enabled in (False,True):
            state.update(apply=enabled,n=0,all=False)
            pred,conf=post(model(tensor.to(device)))[0]
            rows.append(record(r['id'],r['gt'],pred,conf,masked=enabled,n_masked=state['n'],all_fallback=state['all'],
                               pair_id=r['pair_id'],scene=r['scene'],bucket=r['bucket'],severity=r['severity']))
        if (i+1)%512==0:
            print(i+1,len(items),flush=True)
    for h in handles:
        h.remove()
    finish('zero-mask',rows,dict(scores={str(a):stats([r for r in rows if r['masked']==a]) for a in [False,True]},
           manifest_sha256=digest(manifest),layer=layer,script_sha256=digest(__file__),
           policy='All RGB >=250; at least half of a token spatial footprint, final global mixer only; preserve original if every key masked.'),
           'svtr',device,'glare-dev')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--device',default='cpu')
    args=cli.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        evaluate(args.device)
