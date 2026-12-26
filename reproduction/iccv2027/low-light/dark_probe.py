"""C L0. Frozen paired light sweep, token sigma and clean/low-light similarity."""
import argparse
from collections import defaultdict
import json
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from diagnostics import darken
from infer import image_tensor,load,finish,record
from protocol import OUT,ROOT,digest,stats


def example(row,k):
    path=ROOT/row['file']
    assert digest(path)==row['sha256']
    with Image.open(path) as im:
        image=im.convert('RGB')
    if k!=1:
        image=darken(image,k,int(row['pixel_sha256'][:8],16)+k)
    return image_tensor(image,'svtr',12)[None]


def run(placement,limit,device):
    manifest=OUT/'valid.json'
    inputs=json.loads(manifest.read_text())['records']
    if limit:
        inputs=inputs[:limit]
    model,cfg,post=load('svtr',device)
    layers={n:m for n,m in model.encoder.named_modules() if isinstance(m,torch.nn.LayerNorm)}
    original={n:m.eps for n,m in layers.items()}
    clean={}
    samples=defaultdict(list)
    k=1
    def hook(name):
        def observe(module,ins,out):
            # Same 16 regularly spaced tokens in clean/dark for this image and layer.
            t=ins[0].reshape(-1,ins[0].shape[-1]).float()
            ix=torch.linspace(0,len(t)-1,min(16,len(t)),device=device).long()
            sigma=t[ix].std(-1,unbiased=False)
            v=out.reshape(-1,out.shape[-1])[ix].float()
            if k==1:
                clean[name]=v
            cos=F.cosine_similarity(v,clean[name],dim=-1)
            samples[name,k].append(torch.stack((sigma,cos)).cpu().numpy())
        return observe

    summaries={}
    hooks=[]
    if placement:
        baseline=json.loads((OUT/'dark-probe/result.json').read_text())
        assert baseline['manifest_sha256']==digest(manifest)
        names=list(layers)
        count=(len(names)+2)//3
        selected={'all':names,'first':names[:count],'last':names[-count:]}[placement]
        settings=('p10','p25','p50')
    else:
        hooks=[m.register_forward_hook(hook(n)) for n,m in layers.items()]
        settings=('default',)
    rows=[]
    for setting in settings:
        if placement:
            for n in selected:
                layers[n].eps=baseline['layer_stats'][n]['clean_sigma'][setting]**2
        start=len(rows)
        for i,item in enumerate(inputs):
            for k in ((1,20) if placement else (1,4,8,20,50)):
                pred,conf=post(model(example(item,k).to(device)))[0]
                rows.append(record(item['id'],item['gt'],pred,conf,k=k,setting=setting,stratum=item['stratum']))
            if (i+1)%500==0:
                print(setting,i+1,flush=True)
        for factor in (1,20) if placement else (1,4,8,20,50):
            summaries[f'{setting}-k{factor}']=stats([r for r in rows[start:] if r['k']==factor])
    for h in hooks:
        h.remove()
    details={}
    if not placement:
        for n in layers:
            sig=np.concatenate(samples[n,1],axis=1)[0]
            details[n]=dict(eps=original[n],clean_sigma=dict(zip(('p10','p25','p50'),np.quantile(sig,[.1,.25,.5]).tolist())),levels={})
            for factor in (1,4,8,20,50):
                sigma,cos=np.concatenate(samples[n,factor],axis=1)
                quarters=np.array_split(np.argsort(sigma,kind='stable'),4)
                details[n]['levels'][factor]=dict(median_sigma=float(np.median(sigma)),
                    cos_by_sigma_quartile=[float(cos[q].mean()) for q in quarters])
    key='epsilon-'+placement if placement else 'dark-probe'
    if limit:
        key='smoke/'+key
    finish(key,rows,dict(manifest_sha256=digest(manifest),scores=summaries,layer_stats=details,
         altered_layers=selected if placement else [],noise_protocol_sha256=digest(ROOT/'diagnostics.py'),
         probe_sha256=digest(__file__),unique_images=len(inputs)),'svtr',device,'training-side development',limit)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('placement',choices=['all','first','last'],nargs='?')
    cli.add_argument('--limit',type=int,default=0)
    cli.add_argument('--device',default='cuda')
    args=cli.parse_args()
    with torch.inference_mode():
        run(args.placement,args.limit,args.device)
