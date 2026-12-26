"""Paired embedding spatial variance on saturation-matched stem positions."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from infer import load, image_tensor
from protocol import ROOT, OUT, SVTR, digest, save

DIR=OUT/'rectified'
LABEL='glare-patch-variance'
METHOD=Path(__file__).with_name('patch-variance-protocol.md')

def read_rgb(row):
    path=ROOT/row['file']
    assert digest(path)==row['sha256']
    with Image.open(path) as im:return np.array(im.convert('RGB'))

def masks(a,b,polygon,shape,device):
    def pool(mask):
        resized=F.interpolate(torch.as_tensor(mask,device=device,dtype=torch.float32)[None,None],size=shape,mode='area')
        return F.avg_pool2d(resized,7,4,3,count_include_pad=True).flatten()
    area=pool(polygon)
    high=(b>=250).all(-1)
    low=(a>=250).all(-1)
    return ((area>=.9)&(pool(polygon&high&~low)>=.8*area)&(pool(polygon&low)<=.05*area))

@torch.inference_mode()
def run():
    source=DIR/'glare.json'
    receipt=json.loads((DIR/'glare-svtr/result.json').read_text())
    pred_file=DIR/'glare-svtr/predictions.jsonl'
    assert digest(source)==receipt['manifest_sha256'] and digest(pred_file)==receipt['predictions_sha256']
    assert digest(SVTR/'weights/base/best.pth')==receipt['checkpoint_sha256']
    pred={r['id']:r for line in pred_file.open() if (r:=json.loads(line))}
    rows=json.loads(source.read_text())['records']
    clean={r['pair_id']:r for r in rows if r['severity']==0}
    high=[r for r in rows if r['severity']==3 and r['sat_new']>.3]
    model,cfg,post=load('svtr','cuda')
    cap=cfg['Eval']['loader'].get('max_ratio',12)
    result=[]
    for row in high:
        pair=clean[row['pair_id']]
        a,b=(read_rgb(r) for r in (pair,row))
        path=ROOT/row['polygon_mask']
        assert digest(path)==row['mask_sha256']
        with Image.open(path) as im:polygon=np.array(im)>0
        assert abs((polygon&(b>=250).all(-1)&~(a>=250).all(-1)).sum()/polygon.sum()-row['sat_new'])<1e-8
        tensors=[image_tensor(Image.fromarray(i),'svtr',cap) for i in (a,b)]
        x=torch.stack(tensors).cuda()
        flag=masks(a,b,polygon,x.shape[-2:],x.device)
        if flag.sum()<2:continue
        out,(h,w)=model.encoder.pope(x)
        vectors=out.flatten(2).transpose(1,2) if out.ndim==4 else out
        assert vectors.shape[:2]==(2,h*w) and h*w==len(flag)
        variances=vectors[:,flag].var(dim=1,unbiased=False).mean(-1).tolist()
        result.append(dict(id=row['id'],scene=row['scene'],patches=int(flag.sum()),normal_var=variances[0],saturated_var=variances[1],
                           normal_correct=pred[pair['id']]['correct'],saturated_correct=pred[row['id']]['correct']))
    scenes={r['scene'] for r in result}
    grouped=np.asarray([[sum(r[k] for r in result if r['scene']==scene) for k in
                         ('saturated_var','normal_var','normal_correct','saturated_correct')]+
                         [sum(r['scene']==scene for r in result)] for scene in sorted(scenes)])
    stat=lambda x: (x[...,0]/x[...,1],100*(x[...,2]-x[...,3])/x[...,4])
    ratio,drop=stat(grouped.sum(0))
    sampled=np.random.default_rng(42).integers(0,len(scenes),(10000,len(scenes)))
    intervals=np.quantile(stat(grouped[sampled].sum(1)),[.025,.975],axis=1).T.tolist()
    save(OUT/LABEL/'result.json',dict(passes=bool(ratio<.3 and drop>=8),variance_ratio=float(ratio),word_drop_pp=float(drop),ci95=intervals,
              n_unfiltered=len(high),n=len(result),scenes=len(scenes),protocol_sha256=digest(METHOD),
              predictions_sha256=digest(pred_file),manifest_sha256=digest(source),rows=result))
    print(len(result),ratio,drop,intervals)
if __name__=='__main__':
    torch.set_num_threads(2)
    run()
