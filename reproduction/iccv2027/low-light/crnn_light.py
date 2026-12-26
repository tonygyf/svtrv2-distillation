from pathlib import Path
"""Frozen CRNN BatchNorm reference, same C images/degradations, released CRNN input geometry."""
import json
import sys
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF,InterpolationMode
from diagnostics import darken
from infer import record
from protocol import OUT,ROOT,SEED,save,digest,stats

repo=ROOT/'assets/parseq'
sys.path[:0]=[str(repo),str(Path('/opt/iccv/parseq') if Path('/opt/iccv/parseq').is_dir() else ROOT/'assets/parseq-deps')]
from strhub.data.utils import CTCTokenizer
from strhub.models.crnn.model import CRNN
from strhub.models.utils import _get_config


def evaluate():
    cfg=_get_config('crnn')
    token=CTCTokenizer(cfg['charset_train'])
    model=CRNN(cfg['img_size'][0],3,len(token),cfg['hidden_size'],cfg['leaky_relu'])
    ckpt=ROOT/'assets/crnn-679d0e31.pt'
    assert digest(ckpt).startswith('679d0e31')
    state=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert all(k.startswith('model.') for k in state)
    model.load_state_dict({k.removeprefix('model.'):v for k,v in state.items()},strict=True)
    model.eval()
    manifest=OUT/'valid.json'
    inputs=json.loads(manifest.read_text())['records']
    clean={} ; values=defaultdict(list)
    factor=1
    def observer(name):
        def watch(module,args,out):
            a=args[0].flatten(2)
            ix=torch.linspace(0,a.size(2)-1,min(16,a.size(2))).long()
            v=out.flatten(2)[:,:,ix]
            if factor==1:
                clean[name]=v.clone()
            values[name,factor].append(torch.stack([a[:,:,ix].std(1,unbiased=False),F.cosine_similarity(v,clean[name],dim=1)],0).reshape(2,-1).numpy())
        return watch
    hooks=[m.register_forward_hook(observer(n)) for n,m in model.named_modules() if isinstance(m,torch.nn.BatchNorm2d)]
    rows=[]
    for i in range(0,len(inputs),16):
        batch=inputs[i:i+16]
        pics=[]
        for r in batch:
            path=ROOT/r['file']
            assert digest(path)==r['sha256']
            with Image.open(path) as im:
                pics.append(im.convert('RGB'))
        for factor in (1,4,8,20,50):
            frames=[]
            for r,pic in zip(batch,pics,strict=True):
                img=pic if factor==1 else darken(pic,factor,int(r['pixel_sha256'][:8],16)+factor)
                frames.append(TF.normalize(TF.to_tensor(TF.resize(img,cfg['img_size'],InterpolationMode.BICUBIC)),[.5]*3,[.5]*3))
            preds,conf=token.decode(model(torch.stack(frames)).softmax(-1))
            for r,p,c in zip(batch,preds,conf,strict=True):
                rows.append(record(r['id'],r['gt'],p,float(c.mean()),k=factor))
        if (i//16)%32==0:
            print(i,len(inputs),flush=True)
    for h in hooks:
        h.remove()
    layers={}
    for (name,k),pieces in values.items():
        s,c=np.concatenate(pieces,axis=1)
        layers.setdefault(name,{})[k]=dict(median_sigma=float(np.median(s)),
                cos_by_sigma_quartile=[float(c[q].mean()) for q in np.array_split(np.argsort(s,kind='stable'),4)])
    out=OUT/'crnn-light'
    out.mkdir(exist_ok=True)
    f=out/'predictions.jsonl'
    f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    save(out/'result.json',dict(scores={k:stats([r for r in rows if r['k']==k]) for k in (1,4,8,20,50)},
         manifest_sha256=digest(manifest),layer_stats=layers,checkpoint_sha256=digest(ckpt),predictions_sha256=digest(f),
         seed=SEED,device='cpu',split='5k training-side Dev',code_sha256=digest(__file__),
         limit='architectures, input geometry and pretraining differ; descriptive BN control'))


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():
        evaluate()
