"""Single-view official SVTRv2 with matched-quota augmentation curricula."""
import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,seed_everything
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.train import digest
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.stage5_curriculum.policy import Allocation,CurriculumPairs,curriculum_collate,POLICIES,WARMUP


def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',choices=POLICIES,required=True);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);p.add_argument('--smoke-epoch',type=int,default=1)
    a=p.parse_args();assert a.smoke_steps or a.smoke_epoch==1
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,objective,decoder,cfg=official_components();model.cuda();initial=digest(model);params=tuple(model.parameters())
    data=CurriculumPairs(a.seed);sampler=GeometryBatchSampler(data.items,a.seed);controller=Allocation(data.items,sampler.buckets,a.seed,a.policy)
    assert len(data)==16522 and len(sampler)==130
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    opt,scheduler=optimizer_for(model,cfg,30,len(sampler));capture={}
    handle=objective.ctc_loss.loss_func.register_forward_hook(lambda m,i,o:capture.update(per_ctc=o.detach().float()))
    sources=set((ROOT/'reproduction/textzoom/stage5_curriculum').glob('*.py'))
    for name in ('aligned','domain_transfer'):sources.update((ROOT/f'reproduction/textzoom/{name}').glob('*.py'))
    for name in ('modeling','losses','optimizer','preprocess'):sources.update((ROOT/'openrec'/name).rglob('*.py'))
    sources.update([ROOT/'reproduction/textzoom/data.py',ROOT/'reproduction/textzoom/geometry/data.py',ROOT/'reproduction/common.py',ROOT/'tools/data/ratio_dataset_tvresize.py',ROOT/'weights/tiny/config.yml'])
    config=vars(a)|dict(method='Stage5-'+a.policy.title(),epochs=30,batch_size=128,train_samples=16522,dev_samples=837,
        initialization_sha256=initial,official_loss=cfg['Loss'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'),pretrained_sha256=sha(ROOT/'weights/tiny/best.pth'),
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sorted(sources)},commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        warmup_epochs=WARMUP,quota='equal three severities within MSR/length strata, same for each policy and epoch',
        perturbation={'none':[1.,0.],'mild':[.85,.01],'strong':[.65,.025]},
        score='previous observed training CTC NLL / target length; EMA .7; infeasible zero_infinity paths score50; reflects augmented view, not intrinsic difficulty',
        policies='random assignment; static rank frozen after shared warmup; dynamic updated rank. Easy->strong, hard->none',
        selection='fixed Last on exposed Dev837; no Test/ESTR; known curriculum adaptation, no novelty claim')
    if (out/'config.json').exists():assert read(out/'config.json')==config,'Do not overwrite changed source/config'
    else:save(out/'config.json',config)
    if (out/'completed.json').exists():return
    start=1;step=exposures=0;best=-1.;warmup_digest=None
    if (out/'last.pth').exists():
        s=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(s['state_dict'],strict=True);opt.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler'])
        start=s['epoch']+1;step=s['global_step'];exposures=s['exposures'];best=s['best_dev_accuracy'];warmup_digest=s['warmup_digest'];controller.load_state_dict(s['controller'])
        torch.set_rng_state(s['rng_torch']);torch.cuda.set_rng_state_all(s['rng_cuda']);random.setstate(s['rng_python']);np.random.set_state(s['rng_numpy']);del s
        path=out/'events.jsonl';path.write_text(''.join(l+'\n' for l in path.read_text().splitlines() if json.loads(l)['epoch']<start))
    begin_all=time.monotonic()
    with (out/'events.jsonl').open('a',buffering=1) as stream:
        def emit(r):stream.write(json.dumps(r,allow_nan=False)+'\n');print(json.dumps(r,allow_nan=False),flush=True)
        for epoch in range(start,31):
            data.epoch=epoch;sampler.seed=a.seed+epoch
            plan_epoch=a.smoke_epoch if a.smoke_steps else epoch
            if a.smoke_steps and plan_epoch>WARMUP:controller.scores=np.linspace(0,1,len(data))
            data.levels=controller.plan(plan_epoch);assignment=data.levels.copy()
            loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=curriculum_collate,generator=torch.Generator().manual_seed(a.seed+epoch))
            model.train();begin=time.monotonic();seen=0;invalid=[];order=hashlib.sha256();inputs=hashlib.sha256();counts=[0,0,0]
            totals={k:0. for k in ('ctc_loss','sgm_loss','supervised_loss')};scores_this=np.full(len(data),np.nan)
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);tokens=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                opt.zero_grad(set_to_none=True);values={k:0. for k in totals}
                for g in groups:
                    x=g['lr'].cuda();labels=[v.cuda() for v in g['labels']]
                    _,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,tokens)
                    per=capture.pop('per_ctc').cpu().tolist()
                    target,lengths=labels[-2],labels[-1];t=x.shape[-1]//4
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device='cuda')[None]<lengths[:,None]-1)).sum(1)
                    bad=((lengths+repeats)>t).tolist()
                    # zero_infinity keeps supervision finite; zero must not imply easy.
                    per=[50*controller.lengths[controller.index[key]] if invalid_path else loss for key,loss,invalid_path in zip(g['id'],per,bad)]
                    controller.observe(g['id'],per)
                    for key,loss in zip(g['id'],per):scores_this[controller.index[key]]=loss/max(1,controller.lengths[controller.index[key]])
                    if not torch.isfinite(sup):raise FloatingPointError('nonfinite supervised loss')
                    sup.backward()
                    # MSR determines T=W/4; detect infeasible targets without extra forward.
                    invalid.extend(key for key,flag in zip(g['id'],bad) if flag)
                    for level in g['severity']:counts[level]+=1
                    order.update(('\n'.join(g['id'])+'\n').encode());inputs.update(g['lr'].numpy().tobytes())
                    for k,v in [('supervised_loss',sup),('ctc_loss',ctc),('sgm_loss',sgm)]:values[k]+=float(v.detach())
                grad=torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);assert grad>0
                opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                for k,v in values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,lr=opt.param_groups[0]['lr'],grad_norm=float(grad),**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            if not a.smoke_steps:assert np.isfinite(scores_this).all() and seen==16522
            np.savez_compressed(out/f'allocation-epoch{epoch:02}.npz',severity=assignment,observed_difficulty=scores_this,ema=controller.scores)
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,severity_counts=counts,infeasible_ids=invalid,sample_order_sha256=order.hexdigest(),augmented_input_sha256=inputs.hexdigest(),allocation_sha256=hashlib.sha256(assignment.tobytes()).hexdigest(),**{k:v/seen for k,v in totals.items()}))
            metric=evaluate(model,decoder,dev,out/'last-dev-predictions.jsonl');improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
            emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if epoch==WARMUP:warmup_digest=digest(model)
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            payload=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=step,exposures=exposures,best_dev_accuracy=best,warmup_digest=warmup_digest,controller=controller.state_dict(),config=config,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            save(out/'progress.json',dict(epoch=epoch,step=step,last=metric,elapsed_seconds=time.monotonic()-begin_all,remaining_seconds=(30-epoch)*(time.monotonic()-begin_all)/(epoch-start+1)))
            if a.smoke_steps:break
    handle.remove();assert digest(model)!=initial
    if not a.smoke_steps:assert step==3900 and exposures==495660
    save(out/'completed.json',dict(method=config['method'],seed=a.seed,epochs=epoch,global_step=step,exposures=exposures,smoke=bool(a.smoke_steps),last=metric,warmup_digest=warmup_digest,
         training_parameters=sum(p.numel() for p in params),inference_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('decoder.gtc_decoder.')),student_updated=True,elapsed_seconds=time.monotonic()-begin_all))

if __name__=='__main__':main()
