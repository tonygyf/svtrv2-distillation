"""Frozen positive-only paired counterfactual; no training or test-set tuning."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from screen import natural_items,mask
from validate import pos_rows,sha

def noise_restore(v,saturated,normal,sid):
 """Make each saturated-channel variance at least the same-image normal variance.
 Innovation is mean-zero and orthogonal to the centered original channel.
 """
 import torch
 hit=int(saturated.sum())
 clear=int(normal.sum())
 if hit<3 or clear<2:
  return v,{'changed':False,'reason':'insufficient_sites','sat_sites':hit,'normal_sites':clear}
 x=v[saturated].float()
 ref=v[normal].float()
 center=x-x.mean(0,keepdim=True)
 vx=(center**2).mean(0)
 vr=ref.var(0,unbiased=False)
 deficit=(vr-vx).clamp_min(0.)
 seed=int.from_bytes(hashlib.sha256(('glare-restore-v1:'+sid).encode()).digest()[:8],'big')
 rng=np.random.default_rng(seed)
 z=torch.as_tensor(rng.standard_normal(size=tuple(x.shape),dtype=np.float32),device=x.device)
 z=z-z.mean(0,keepdim=True)
 denom=(center**2).sum(0,keepdim=True)
 z=z-center*((z*center).sum(0,keepdim=True)/denom.clamp_min(1e-30))
 power=z.square().mean(0)
 restored_channels=(power>1e-20)&(deficit>1e-20)
 scale=torch.where(restored_channels,(deficit/power.clamp_min(1e-20)).sqrt(),0.)
 if not bool(restored_channels.any()):
  return v,{'changed':False,'reason':'no_restorable_deficit','sat_sites':hit,'normal_sites':clear}
 y=(x+z*scale).to(v.dtype)
 w=v.clone()
 w[saturated]=y
 vy=y.float().var(0,unbiased=False)
 return w,{'changed':True,'sat_sites':hit,'normal_sites':clear,'channels_restored':int(restored_channels.sum()),
            'mean_var_sat_pre':float(vx.mean()),'mean_var_normal':float(vr.mean()),
            'mean_var_sat_post':float(vy.mean()),'mean_abs_feature_mean_shift':float((y.float().mean(0)-x.mean(0)).abs().mean())}

def footprint(roi,sat,shape,device):
 import torch
 from torch.nn import functional as F
 def pool(x):
  x=F.interpolate(torch.as_tensor(x.copy(),dtype=torch.float32,device=device)[None,None],size=shape,mode='area')
  return F.avg_pool2d(x,7,4,3,count_include_pad=True).flatten()
 domain=pool(roi);covered=pool(sat)
 return ((domain>=.90)&(covered>=.80*domain),(domain>=.90)&(covered<=.05*domain))

def require_observational_pass(p):
 idx,positives=pos_rows(p)
 t=json.loads(p.stage1.read_text())
 decision=Path(__file__).with_name('variance-restoration-protocol.md')
 median=t.get('median_glare_ratio')
 if t.get('passes') is not True or median is None or not median<.4 or t.get('weighted_word_drop_pp',0)<5:
  raise ValueError('Refusing variance restoration: Stage 1 observational gate did not pass')
 if t.get('decision_protocol_sha256')!=sha(decision) or t.get('glare_review_sha256')!=sha(p.review) or t.get('protocol_sha256')!=sha(Path(__file__).with_name('protocol.md')):
  raise ValueError('Stage 1 receipt does not match the frozen protocol or supplied review')
 old={r['id']:r for r in t['rows'] if r['group']=='glare'}
 if set(old)!=set(positives):
  raise ValueError('Stage 1 positive cohort differs')
 return t,old

def evaluation(p):
 import torch
 torch.set_num_threads(2)
 from infer import load,image_tensor,record
 from protocol import SVTR,save
 t,old=require_observational_pass(p)
 checkpoint=SVTR/'weights/base/best.pth'
 if sha(checkpoint)!=t['checkpoint_sha256']:
  raise ValueError('The observational and intervention checkpoints differ')
 model,cfg,post=load('svtr',p.device)
 cap=cfg['Eval']['loader'].get('max_ratio',12)
 results=[]
 with torch.inference_mode():
  for row,img,roi,_ in natural_items():
   sid=row['id']
   if sid not in old:continue
   x=image_tensor(img,'svtr',cap)[None].to(p.device)
   hit,clear=footprint(roi,mask(img,roi),x.shape[-2:],x.device)
   prev=old[sid]
   pred0,c0=post(model(x))[0]
   baseline=record(sid,row['gt'],pred0,c0,scene=row['scene'],source=row['source'])
   if baseline['pred']!=prev['pred'] or baseline['gt']!=prev['gt'] or baseline['correct']!=prev['correct']:
    raise ValueError(f'Original prediction drift from verified Stage 1: {sid}')
   stat={}
   def adapt(_module,_args,out):
    feat,(h,w)=out
    v=feat.flatten(2).transpose(1,2) if feat.ndim==4 else feat
    if v.shape[:2]!=(1,h*w) or h*w!=len(hit):
     raise ValueError('Stem dimensions differ from frozen spatial footprint')
    y,receipt=noise_restore(v[0],hit,clear,sid);stat.update(receipt)
    if not receipt['changed']:return out
    adapted=y.unsqueeze(0)
    if feat.ndim==4:adapted=adapted.transpose(1,2).reshape_as(feat)
    return adapted,(h,w)
   hook=model.encoder.pope.register_forward_hook(adapt)
   try:pred1,c1=post(model(x))[0]
   finally:hook.remove()
   intervention=record(sid,row['gt'],pred1,c1,**stat)
   if not stat.get('changed') and pred0!=pred1:raise ValueError('Identity path changed prediction without added noise')
   results.append({'id':sid,'baseline':baseline,'intervention':intervention})
 if len(results)!=len(old):raise ValueError('Not all reviewed positives were recovered')
 n=len(results)
 rescue=sum(not r['baseline']['correct'] and r['intervention']['correct'] for r in results)
 regress=sum(r['baseline']['correct'] and not r['intervention']['correct'] for r in results)
 discord=rescue+regress
 p_exact=sum(math.comb(discord,i) for i in range(rescue,discord+1))/2**discord if discord else 1.
 pre=sum(r['baseline']['correct'] for r in results)
 post=sum(r['intervention']['correct'] for r in results)
 delta=100*(rescue-regress)/n
 grouped={}
 for source in sorted({r['baseline']['source'] for r in results}):
  rows=[r for r in results if r['baseline']['source']==source]
  grouped[source]=dict(n=len(rows),baseline_correct=sum(r['baseline']['correct'] for r in rows),
    intervention_correct=sum(r['intervention']['correct'] for r in rows),
    rescued=sum(not r['baseline']['correct'] and r['intervention']['correct'] for r in rows),
    regressed=sum(r['baseline']['correct'] and not r['intervention']['correct'] for r in rows))
 rng=np.random.default_rng(42)
 values=np.array([int(r['intervention']['correct'])-int(r['baseline']['correct']) for r in results])
 ci=(100*np.quantile(values[rng.integers(len(values),size=(10000,len(values)))].mean(1),[.025,.975])).tolist()
 meta=dict(n=n,n_intervened=sum(r['intervention']['changed'] for r in results),
     baseline_correct=pre,intervention_correct=post,acc_gain_pp=delta,acc_gain_ci95_pp=ci,
     rescued=rescue,regressed=regress,net=rescue-regress,passes=rescue>=5 and regress<=2,
     exact_p_one_sided=p_exact,per_source=grouped,
     checkpoint_sha256=t['checkpoint_sha256'],stage1_summary_sha256=sha(p.stage1),
     protocol_sha256=sha(Path(__file__).with_name('variance-restoration-protocol.md')),
     review_sha256=sha(p.review),diagnostic_only=True,rows=results)
 p.out.mkdir(exist_ok=False,parents=True)
 save(p.out/'summary.json',meta)
 print({k:v for k,v in meta.items() if k!='rows'},flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--stage1',type=Path,required=True);ap.add_argument('--screen',type=Path,required=True)
 ap.add_argument('--review',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
 evaluation(ap.parse_args())
