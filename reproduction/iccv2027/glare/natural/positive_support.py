"""Positive-cohort support audit only; no unreviewed controls or pass/fail decision."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from infer import load,image_tensor,record
from protocol import SVTR,save
from restore_variance import footprint
from screen import natural_items,mask
from validate import pos_rows,sha,variance
def main(a):
 _,positive=pos_rows(a)
 torch.set_num_threads(2)
 model,cfg,post=load('svtr',a.device)
 cap=cfg['Eval']['loader'].get('max_ratio',12)
 rows=[]
 with torch.inference_mode():
  for r,im,roi,_ in natural_items():
   if r['id'] not in positive:continue
   x=image_tensor(im,'svtr',cap)[None].to(a.device)
   hit,clear=footprint(roi,mask(im,roi),x.shape[-2:],x.device)
   output=[]
   hook=model.encoder.pope.register_forward_hook(lambda _mod,_args,out:output.append(out))
   try:pred,conf=post(model(x))[0]
   finally:hook.remove()
   feat,(h,w)=output[0]
   v=feat.flatten(2).transpose(1,2) if feat.ndim==4 else feat
   assert v.shape[:2]==(1,h*w) and h*w==len(hit)
   v=v[0].float();hs=int(hit.sum());ns=int(clear.sum())
   den=variance(v[clear]) if min(hs,ns)>=2 else 0
   ratio=variance(v[hit])/den if den>0 else None
   rows.append(record(r['id'],r['gt'],pred,conf,source=r['source'],scene=r['scene'],ratio=ratio,sat_sites=hs,normal_sites=ns))
 assert len(rows)==len(positive)==len({r['id'] for r in rows})
 valid=[r['ratio'] for r in rows if r['ratio'] is not None]
 stats=dict(n=len(rows),correct=sum(r['correct'] for r in rows),n_supported=len(valid),n_unsupported=len(rows)-len(valid),
            median_ratio=float(np.median(valid)) if valid else None,
            checkpoint_sha256=sha(SVTR/'weights/base/best.pth'),positive_review_sha256=sha(a.review),
            scope='positive-only support audit; no controls and no observational decision',
            protocol_sha256=sha(Path(__file__).with_name('protocol.md')),rows=rows)
 a.out.mkdir(exist_ok=False)
 save(a.out/'positive-support.json',stats)
 print({k:v for k,v in stats.items() if k!='rows'},flush=True)
 print('Unsupported cards:',[positive[r['id']]['card'] for r in rows if r['ratio'] is None],flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--screen',type=Path,required=True);ap.add_argument('--review',type=Path,required=True)
 ap.add_argument('--out',type=Path,required=True);ap.add_argument('--device',default='cuda',choices=['cpu','cuda'])
 main(ap.parse_args())
