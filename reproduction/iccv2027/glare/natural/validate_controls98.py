"""Freeze matched controls, then gate SVTRv2 natural-glare evaluation on human review."""
import argparse,csv,hashlib,json,math,random
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from screen import SOURCES,natural_items,mask,write_cards
LABELS={'glare','white_background','other','uncertain'}
CLABELS={'no_glare','glare','uncertain'}
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rs,keys):
 with p.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rs)
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pos_rows(paths):
 index={r['id']:r for r in rows(paths.screen/'card-index.csv')}
 labels=rows(paths.review)
 if (len(index)!=50 or len(labels)!=50 or set(r['id'] for r in labels)!=set(index) or
     any(r['review_label'].strip() not in LABELS for r in labels)):
  raise ValueError('Gate: all 50 selected IDs must have one valid human review label before use')
 positive={r['id']:index[r['id']] for r in labels if r['review_label'].strip()=='glare'}
 if len(positive)<30:raise ValueError(f'Gate: only {len(positive)}/50 human-confirmed glare; need at least 30 to evaluate')
 return index,positive
def controls(p):
 family,pos=pos_rows(p)
 weight=Counter(r['source'] for r in pos.values())
 quota={k:100*v//len(pos) for k,v in weight.items()}
 for k in sorted(weight,key=lambda k:(-(100*weight[k]%len(pos)),k))[:100-sum(quota.values())]:
  quota[k]+=1
 blocked={(r['source'],r['scene']) for r in family.values()}
 pool=defaultdict(list)
 for r,im,roi,_ in natural_items():
  if r['source'] not in quota or (r['source'],r['scene']) in blocked or not roi.any():continue
  rate=mask(im,roi).sum()/roi.sum()
  if rate<=.05:pool[r['source']].append(dict(r,saturation=float(rate)))
 selected=[]
 rng=random.Random(42)
 for s,target in quota.items():
  rng.shuffle(pool[s]); seen=set()
  for r in pool[s]:
   if r['scene'] in seen:continue
   seen.add(r['scene']);selected.append(r)
   if len(seen)==target:break
  if len(seen)!=target:raise ValueError(f'Insufficient controls from {s}')
 p.out.mkdir(exist_ok=False)
 fields=['id','source','scene','saturation']
 write(p.out/'controls-index.csv',selected,fields)
 write(p.out/'controls-review.csv',selected,fields+['review_label','review_note'])
 write_cards(p.out,selected)
 (p.out/'natural-glare-review.pdf').rename(p.out/'natural-glare-controls.pdf')
 print('Control pool frozen, await human label:',quota,flush=True)
def variance(t):
 return t.var(dim=0,unbiased=False).mean().item()
def evaluate(p):
 import torch
 from torch.nn import functional as F
 from infer import load,image_tensor,record
 from protocol import SVTR,save
 index,positive=pos_rows(p)
 fullindex={r['id']:r for r in rows(p.controls_dir/'control-card-index.csv')}
 labels=rows(p.control_review)
 rejected={'IC15:000001365':67,'IC15:000000421':87}
 if len(fullindex)!=100 or len(labels)!=100 or len({r['id'] for r in labels})!=100 or set(r['id'] for r in labels)!=set(fullindex):
  raise ValueError('Gate: all originally selected IDs must be reviewed once')
 for r in labels:
  sid=r['id']; prior=fullindex[sid]
  if int(r['card'])!=int(prior['card']) or r['source']!=prior['source'] or r['scene']!=prior['scene']:
   raise ValueError(f'Review mapping changed: {sid}')
  if sid in rejected and int(r['card'])!=rejected[sid]:raise ValueError('Rejected card mapping changed')
  if r['review_label']!=('owner_rejected' if sid in rejected else 'no_glare'):
   raise ValueError(f'Unexpected label: {sid}')
 cindex={sid:r for sid,r in fullindex.items() if sid not in rejected}
 if Counter(r['source'] for r in cindex.values())!={'ICDAR2015':88,'Total-Text':10}:
  raise ValueError('Control source counts changed')
 if Counter(r['source'] for r in positive.values())!={'ICDAR2015':27,'Total-Text':3}:
  raise ValueError('Positive source counts changed')
 model,cfg,post=load('svtr',p.device)
 cap=cfg['Eval']['loader'].get('max_ratio',12)
 out=[]
 def probe(roi,sat,shape,device):
  def pool(x):
   x=F.interpolate(torch.as_tensor(x.copy(),dtype=torch.float32,device=device)[None,None],size=shape,mode='area')
   return F.avg_pool2d(x,7,4,3,count_include_pad=True).flatten()
  domain=pool(roi);covered=pool(sat)
  return ((domain>=.90)&(covered>=.80*domain),(domain>=.90)&(covered<=.05*domain))
 def probes(which,group,controlsizes=None):
  rng=np.random.default_rng(42)
  for t,im,roi,_ in natural_items():
   if t['id'] not in which:continue
   x=image_tensor(im,'svtr',cap)[None].to(p.device)
   sat=mask(im,roi)
   hit,clear=probe(roi,sat,x.shape[-2:],x.device)
   got=[]
   handle=model.encoder.pope.register_forward_hook(lambda mod,thein,theout:got.append(theout))
   try:pred,conf=post(model(x))[0]
   finally:handle.remove()
   feat,(h,w)=got[0]
   vectors=feat.flatten(2).transpose(1,2) if feat.ndim==4 else feat
   if vectors.shape[:2]!=(1,h*w) or h*w!=len(hit):raise ValueError('Stem/receptive mask dimension mismatch')
   v=vectors[0].float()
   site_a=int(hit.sum());site_b=int(clear.sum())
   ratio=None
   if group=='glare' and min(site_a,site_b)>=2:
    den=variance(v[clear])
    if den>0:ratio=variance(v[hit])/den
   if group=='control':
    choices=controlsizes[t['source']]
    positions=clear.nonzero().flatten().cpu().numpy()
    usable=[(a,b) for a,b in choices if a+b<=len(positions)]
    if usable:
     site_a,site_b=usable[int(rng.integers(len(usable)))]
     ids=rng.choice(positions,site_a+site_b,replace=False)
     den=variance(v[ids[site_a:]])
     if den>0:ratio=variance(v[ids[:site_a]])/den
   out.append(record(t['id'],t['gt'],pred,conf,source=t['source'],scene=t['scene'],
      group=group,ratio=ratio,site_a=site_a,site_b=site_b,saturation=float(sat.sum()/roi.sum())))
 with torch.inference_mode():
  probes(positive,'glare')
  if len(out)!=len(positive):raise RuntimeError('Missing positive IDs from source')
  sizes=defaultdict(list)
  for r in out:
   if r['ratio'] is not None:sizes[r['source']].append((r['site_a'],r['site_b']))
  probes(cindex,'control',sizes)
 if len(out)!=len(positive)+len(cindex):raise RuntimeError('Missing control IDs from source')
 rng=np.random.default_rng(42)
 metric=np.zeros(10000); drop=0.; table={}; positive_count=len(positive)
 def bootstrap(group):
  by=defaultdict(list)
  for r in group:by[r['scene']].append(r['correct'])
  terms=np.array([(sum(x),len(x)) for x in by.values()])
  sample=terms[rng.integers(len(terms),size=(10000,len(terms)))].sum(1)
  return sample[:,0]/sample[:,1]
 ga=[];co=[]
 for source in SOURCES:
  g=[r for r in out if r['group']=='glare' and r['source']==source]
  c=[r for r in out if r['group']=='control' and r['source']==source]
  if not g:continue
  pp=100*(np.mean([r['correct'] for r in c])-np.mean([r['correct'] for r in g]))
  ga.extend(r['ratio'] for r in g if r['ratio'] is not None)
  co.extend(r['ratio'] for r in c if r['ratio'] is not None)
  weight=len(g)/positive_count
  drop+=pp*weight
  metric+=(bootstrap(c)-bootstrap(g))*100*weight
  table[source]={'glare_correct':sum(r['correct'] for r in g),'glare_n':len(g),'control_correct':sum(r['correct'] for r in c),'control_n':len(c),'drop_pp':float(pp)}
 median=float(np.median(ga)) if ga else None
 ratio_ci=np.quantile(np.median(np.asarray(ga)[rng.integers(len(ga),size=(10000,len(ga)))],axis=1),[.025,.975]).tolist() if ga else None
 p_boot=(1+int((metric<=0).sum()))/(len(metric)+1)
 summ=dict(table=table,glare_ratios=len(ga),control_pseudo_ratios=len(co),median_glare_ratio=median,
    median_glare_ratio_ci95=ratio_ci,weighted_word_drop_pp=float(drop),word_drop_ci95=np.quantile(metric,[.025,.975]).tolist(),
    bootstrap_p_one_sided=p_boot,passes=bool(median is not None and median<.4 and drop>=5),
    decision_protocol_sha256=sha(Path(__file__).with_name('variance-restoration-protocol.md')),
    amendment_sha256=sha(Path(__file__).with_name('controls-98-amendment.md')),
    control_n=len(cindex),excluded_owner_cards=[67,87],no_control_replacement=True,
    original_30_valid_support_passes=len(ga)>=30,original_bootstrap_tail_passes=p_boot<.05,
    original_numerical_and_support_conditions_met=bool(median is not None and median<.4 and drop>=5 and p_boot<.05 and len(ga)>=30),
    original_contract_evaluated=False,stage2_authorized_by_receipt=False,
    source_role='diagnostic only; owner-reviewed 98-control amendment; no model tuning',protocol_sha256=sha(Path(__file__).with_name('protocol.md')),
    glare_review_sha256=sha(p.review),control_review_sha256=sha(p.control_review),
    checkpoint_sha256=sha(SVTR/'weights/base/best.pth'),rows=out)
 p.out.mkdir(exist_ok=False)
 save(p.out/'summary.json',summ)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(7,4.5))
 for label,v in [('Natural glare (saturated/normal)',ga),('Controls (random sites, null)',co)]:
  if v:
   q=np.sort(v); ax.step(q,np.arange(1,len(q)+1)/len(q),where='post',label=f'{label}; n={len(q)}')
 ax.axvline(.4,color='black',linestyle='--',alpha=.5);ax.set_xscale('symlog',linthresh=.01);ax.set_xlabel('Stem spatial-variance ratio');ax.set_ylabel('Empirical CDF');ax.legend();fig.tight_layout();fig.savefig(p.out/'variance-ratio.svg');plt.close(fig)
 print({k:v for k,v in summ.items() if k!='rows'},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('mode',choices=['controls','evaluate'])
 p.add_argument('--screen',type=Path,required=True)
 p.add_argument('--review',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--controls-dir',type=Path)
 p.add_argument('--control-review',type=Path)
 p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
 a=p.parse_args()
 if a.mode=='evaluate' and not (a.controls_dir and a.control_review):p.error('evaluate needs --controls-dir and --control-review')
 (controls if a.mode=='controls' else evaluate)(a)
