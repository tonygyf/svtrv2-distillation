"""Last-checkpoint diagnostic; no optimizer, no parameter/BN update, no training."""
import argparse,hashlib,json,random,statistics,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from torch import nn
from reproduction.common import ROOT,seed_everything
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.staged_aux.quality import intermediate
from reproduction.textzoom.data import normalize
from reproduction.textzoom.dlrg import state_posteriors,feasible
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.train import digest
from reproduction.textzoom.e3_pilot import save,sha
from openrec.modeling.common import DropPath

OUT=ROOT/'reproduction/results/textzoom/quality-mechanism'
RUNS=ROOT/'reproduction/runs'
METHODS={'Q0':('textzoom-domain','Domain-L'),'Q1':('textzoom-order','Order-Mixed'),
         'Q2':('textzoom-order','Order-Reverse'),'Q3':('textzoom-staged-aux','StageAux-S1')}
SEEDS=(42,43,44)


def fixed_data():
    train=OfficialPairs('train',seed=42);train.epoch=30
    sampler=GeometryBatchSampler(train.items,42)
    buckets=[v for k,v in sorted(sampler.buckets.items()) if len(v)>=8]
    rng=np.random.default_rng(20261117)
    # Four buckets and eight examples each; batches remain native geometry homogeneous.
    chosen=[buckets[i] for i in np.linspace(0,len(buckets)-1,4,dtype=int)]
    groups=[]
    for members in chosen:
        idx=rng.choice(members,8,replace=False);groups.append(collate([train[int(i)] for i in idx])[0])
    dev=OfficialPairs('dev',seed=42);dev_idx=rng.choice(len(dev),256,replace=False)
    dev_groups=[]
    for start in range(0,len(dev_idx),32):dev_groups.extend(collate([dev[int(i)] for i in dev_idx[start:start+32]]))
    return groups,dev_groups


def loss_grad(model,objective,cfg,inputs,labels,params,rngseed):
    torch.manual_seed(rngseed);torch.cuda.manual_seed_all(rngseed)
    n=len(inputs);tokens=int((labels[3]+labels[6]).sum())
    _,loss,_,_=supervised_loss(model,objective,cfg,inputs,labels,n,tokens)
    gradients=torch.autograd.grad(loss,params,allow_unused=True)
    return [None if g is None else g.detach().float() for g in gradients]


def group_name(name):
    if name.startswith('encoder.'):return 'encoder'
    if name.startswith('decoder.ctc_decoder.fc.'):return 'ctc_classifier'
    if name.startswith('decoder.ctc_decoder.'):return 'feature_rearrangement'
    if name.startswith('decoder.gtc_decoder.'):return 'sgm'
    return 'other'


def compare_grad(left,right,names):
    acc=defaultdict(lambda:[0.,0.,0.])
    for name,a,b in zip(names,left,right):
        if a is None and b is None:continue
        if a is None:a=torch.zeros_like(b)
        if b is None:b=torch.zeros_like(a)
        dot=float((a*b).sum());u=float(a.square().sum());v=float(b.square().sum())
        for k in ('global',group_name(name)):
            acc[k][0]+=dot;acc[k][1]+=u;acc[k][2]+=v
    return {k:dict(cosine=dot/(u*v)**.5 if u>0 and v>0 else None,
                   norm_ratio=(v/u)**.5 if u>0 else None,lr_norm=u**.5,aux_norm=v**.5)
            for k,(dot,u,v) in acc.items()}


def gradients(model,objective,cfg,batches,method,seed):
    params=tuple(model.parameters());names=[n for n,_ in model.named_parameters()]
    rows=[]
    for mode in ('deterministic','stochastic'):
        model.train()
        for layer in model.modules():
            if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()
            if mode=='deterministic' and isinstance(layer,(DropPath,nn.Dropout,nn.Dropout2d,nn.Dropout3d)):layer.eval()
        for batch_no,g in enumerate(batches):
            x=g['lr'].cuda();hr=g['hr'].cuda();labels=[v.cuda() for v in g['labels']]
            for rep in range(1 if mode=='deterministic' else 3):
                random_seed=20261117+batch_no*17+rep
                base=loss_grad(model,objective,cfg,x,labels,params,random_seed)
                for quality,aux in (('LR',x),('MR',intermediate(hr,3/16)),('HR',hr)):
                    other=loss_grad(model,objective,cfg,aux,labels,params,random_seed)
                    stats=compare_grad(base,other,names)
                    if quality=='LR':assert abs(stats['global']['cosine']-1)<1e-5 and abs(stats['global']['norm_ratio']-1)<1e-5
                    rows.append(dict(method=method,seed=seed,batch=batch_no,mode=mode,repeat=rep,quality=quality,
                                     same_rng_for_branches=True,bn_frozen=True,loss='full 0.1 CTC + SGM',groups=stats))
    return rows


def positions(logits,labels,lengths):
    posterior,_=state_posteriors(logits,labels,lengths)
    weights=posterior[:,:,1::2];weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-12)
    pos=(weights*torch.linspace(0,1,logits.shape[1],device=logits.device)[None,:,None]).sum(1)
    pooled=torch.einsum('btl,btc->blc',weights,logits.float().softmax(-1))
    return pos,pooled


def correctness(gt,pred):
    gt,pred=normalize(gt),normalize(pred);items=[True]*len(gt)
    for op in Levenshtein.editops(gt,pred):
        if op.tag in ('replace','delete'):items[op.src_pos]=False
    return items


def run_features(model,decoder,batches,method,seed):
    model.eval();cached={};rows=[];vectors={}
    hooks=[model.encoder.register_forward_hook(lambda m,i,o:cached.update(enc=o.detach())),
           model.decoder.ctc_decoder.fc.register_forward_pre_hook(lambda m,i:cached.update(pre=i[0].detach())),
           model.decoder.ctc_decoder.fc.register_forward_hook(lambda m,i,o:cached.update(raw=o.detach()))]
    with torch.inference_mode():
        for g in batches:
            x=g['lr'].cuda();hr=g['hr'].cuda();labels=g['labels'][-2].cuda();lengths=g['labels'][-1].cuda();views={}
            for quality,tensor in (('LR',x),('MR',intermediate(hr,3/16)),('HR',hr)):
                output=model(tensor);enc=cached.pop('enc').float().mean((2,3));pre=cached.pop('pre').float().mean(1);logits=cached.pop('raw').float()
                mask=(lengths>0)&feasible(labels,lengths,logits.shape[1]);pos=pool=None
                if mask.all():pos,pool=positions(logits,labels,lengths)
                views[quality]=dict(enc=enc,pre=pre,pred=decode_logits(output,decoder.character),pos=pos,pool=pool)
            for i,key in enumerate(g['id']):
                gt=g['word'][i];length=int(lengths[i]);record=dict(method=method,seed=seed,sample_id=key,ground_truth=gt,
                     pred={v:views[v]['pred'][i] for v in views},valid_occurrences=bool(views['LR']['pos'] is not None),comparisons={})
                vectors[key]=views['LR']['enc'][i].cpu().numpy()
                for a,b in (('LR','MR'),('LR','HR'),('MR','HR')):
                    va,vb=views[a],views[b];pair=dict(encoder_global_cos=float(F.cosine_similarity(va['enc'][i],vb['enc'][i],dim=0)),
                       pre_head_global_cos=float(F.cosine_similarity(va['pre'][i],vb['pre'][i],dim=0)))
                    if va['pos'] is not None:
                        pair['mean_normalized_occurrence_shift']=float((va['pos'][i,:length]-vb['pos'][i,:length]).abs().mean())
                        pa=va['pool'][i,:length].clamp_min(1e-8);pb=vb['pool'][i,:length].clamp_min(1e-8);mid=(pa+pb)/2
                        pair['mean_occurrence_js']=float((.5*(pa*(pa/mid).log()).sum(-1)+.5*(pb*(pb/mid).log()).sum(-1)).mean())
                    record['comparisons'][a+'-'+b]=pair
                rows.append(record)
    for h in hooks:h.remove()
    return rows,vectors


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',default='42,43,44');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    seeds=tuple(int(x) for x in a.seeds.split(','));seed_everything(20261117)
    train,dev=fixed_data();manifest=dict(train_ids=[[k for k in g['id']] for g in train],dev_ids=[k for g in dev for k in g['id']],
      modes='train with BN eval and DropPath/dropout eval vs fixed paired random paths; no optimizer/no update',
      limitations='Last checkpoints only; fixed train32 and exposed Dev256; batchnorm frozen; normalized occurrence is GT-conditioned posterior, not real character coordinates; pooled cosine is descriptive',
      MR='HR bicubic down/up fraction 3/16; MSR selected from native LR, full time axis padding=False')
    save(OUT/'manifest.json',manifest);allg=[];allf=[];vec={};audit=[]
    for seed in seeds:
      for method,(directory,code) in METHODS.items():
        path=RUNS/directory/f'{code}-seed{seed}'/'last.pth';before_sha=sha(path)
        model,objective,decoder,cfg=official_components();state=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(state['state_dict'],strict=True);model.cuda();before=digest(model)
        g=gradients(model,objective,cfg,train,method,seed)
        rows,vs=run_features(model,decoder,dev,method,seed)
        assert digest(model)==before and sha(path)==before_sha,'Model or checkpoint changed during analysis'
        allg.extend(g);allf.extend(rows);vec.update({f'{method}:{seed}:{k}':v for k,v in vs.items()})
        audit.append(dict(method=method,seed=seed,epoch=state['epoch'],checkpoint=str(path.relative_to(ROOT)),sha256=before_sha,parameters_and_buffers_unchanged=True))
        (OUT/'gradients.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in allg))
        (OUT/'features.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in allf))
        save(OUT/'checkpoint-audit.json',audit)
        print(json.dumps(dict(method=method,seed=seed,gradients=len(g),features=len(rows))),flush=True)
        del model,objective,state;torch.cuda.empty_cache()
    np.savez_compressed(OUT/'lr-global-features.npz',**vec)
    save(OUT/'completed.json',dict(checkpoints=len(audit),gradient_rows=len(allg),feature_rows=len(allf),no_training=True,train_samples=32,dev_samples=256))

if __name__=='__main__':main()
