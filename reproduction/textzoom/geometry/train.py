"""LR-only geometry/restoration factorial. Historical trainers remain unchanged."""
import argparse,hashlib,json,math,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.train import digest,encode,ctc,sequence_kd
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.geometry.data import NativePairs,GeometryBatchSampler,grouped_collate
from reproduction.textzoom.geometry.model import GeometryRecognizer,aligned_target,synthetic_lr,reconstruction_loss
from reproduction.textzoom.geometry.diagnose import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--shape',choices=['fixed','safe_ratio'],default='safe_ratio')
    for flag in ['restore','augment','kd']:p.add_argument('--'+flag,action='store_true')
    p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);a=p.parse_args()
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    rec,_,dec=ctc_model('tiny',ROOT/'weights/tiny/best.pth');rng=torch.get_rng_state()
    model=GeometryRecognizer(rec,a.restore).cuda();torch.set_rng_state(rng)
    initial=digest(model);initial_rec=digest(model.recognizer);params=tuple(model.parameters())
    teacher=None;cache={};thash=None;cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state_all()
    if a.kd:
        teacher,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth');teacher=teacher.cuda().eval().requires_grad_(False)
        thash=digest(teacher);teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
        torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(gpu)
    dataset=NativePairs('train',a.shape);sampler=GeometryBatchSampler(dataset.items,a.seed);steps=len(sampler)
    code='GR-Fixed' if a.shape=='fixed' else 'GR-'+''.join(k for k,v in [('R',a.restore),('A',a.augment),('K',a.kd)] if v)
    if code=='GR-':code='GR-Geometry'
    config=vars(a)|dict(method=code,train_samples=len(dataset),dev_samples=837,batch_size=128,lr=1e-4,weight_decay=.05,
        input_protocol='LR-only geometry; safe_ratio has minimum width96; no label-dependent resize',
        teacher_input='paired HR at same shape; frozen original Tiny',student_initial_sha256=initial,recognizer_initial_sha256=initial_rec,
        teacher_state_sha256=thash,KD='original E3-B K4 MC CTC transcript CE, confidence normalized across whole logical batch; first epoch linear warmup',
        reconstruction='Charbonnier lambda1, detached input-only local translation target, radius2',
        augmentation='30% synthetic HR blur/downsample/noise replacements; private RNG; training only',
        selection='fixed Last primary; earliest maximum dev word accuracy Best supplemental',
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sorted((ROOT/'reproduction/textzoom/geometry').glob('*.py'))})
    if (out/'config.json').exists():assert read(out/'config.json')==config,'Configuration/source changed'
    else:save(out/'config.json',config)
    if (out/'completed.json').exists():return
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.05);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs*steps)
    start=1;step=0;exposures=0;best=-1
    if (out/'last.pth').exists():
        state=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(state['state_dict']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
        start=state['epoch']+1;step=state['global_step'];exposures=state['exposures'];best=state['best_dev_accuracy']
        torch.set_rng_state(state['rng_torch']);torch.cuda.set_rng_state_all(state['rng_cuda']);random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy'])
        path=out/'events.jsonl';lines=[x for x in path.read_text().splitlines() if json.loads(x)['epoch']<start];path.write_text('\n'.join(lines)+'\n');del state
    with (out/'events.jsonl').open('a',buffering=1) as log:
        def emit(row):log.write(json.dumps(row,allow_nan=False)+'\n');print(json.dumps(row,allow_nan=False),flush=True)
        for epoch in range(start,a.epochs+1):
            sampler.seed=a.seed+epoch
            loader=DataLoader(dataset,batch_sampler=sampler,num_workers=4,collate_fn=grouped_collate,generator=torch.Generator().manual_seed(a.seed+epoch))
            kd_rng=torch.Generator(device='cuda').manual_seed(a.seed+epoch);aug_rng=torch.Generator(device='cuda').manual_seed(a.seed+10000+epoch)
            model.train();begin=time.monotonic();order=hashlib.sha256();seen=0;totals=dict(ctc_loss=0.,kd_loss=0.,reconstruction_loss=0.,synthetic_samples=0.)
            for bi,groups in enumerate(loader):
                count=sum(len(g['id']) for g in groups);opt.zero_grad(set_to_none=True);prepared=[];denominator=0.
                # Only detached teacher tensors retained between microbatches. One optimizer update per128 examples.
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());lr=g['lr'].cuda();hr=g['hr'].cuda()
                    mask=torch.rand(len(lr),device='cuda',generator=aug_rng)<.3 if a.augment else torch.zeros(len(lr),device='cuda',dtype=torch.bool)
                    if mask.any():lr=lr.clone();lr[mask]=synthetic_lr(hr[mask],aug_rng)
                    target=None
                    if a.restore:
                        target=aligned_target(lr,hr)
                        if mask.any():target[mask]=hr[mask,:,2:-2,2:-2]
                    raw=w=None
                    if teacher is not None:
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(hr)
                        raw=cache.pop('logits');w,_=reliability(raw,g['word'],dec.character,'confidence');denominator+=float(w.sum())
                    prepared.append((g,lr,target,raw,w));totals['synthetic_samples']+=int(mask.sum())
                coefficient=min(1.,(step+1)/steps) if a.kd else 0.;batch_ctc=batch_kd=batch_rec=0.
                for g,lr,target,raw,w in prepared:
                    labels,lengths=encode(g['train_label'],dec.character,'cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):logits,restored=model(lr,return_image=True)
                    # Never silently zero an impossible supervised target.
                    repeats=((labels[:,1:]==labels[:,:-1]) & (torch.arange(labels.shape[1]-1,device='cuda')[None,:]<lengths[:,None]-1)).sum(1)
                    assert bool(((lengths+repeats)<=logits.shape[1]).all()),'Infeasible CTC target'
                    sup=ctc(logits,labels,lengths).sum()/count
                    rec_loss=reconstruction_loss(restored.float(),target).sum()/count if target is not None else sup.new_zeros(())
                    kd=(sequence_kd(logits,raw,4,kd_rng,reduction='none')*w).sum()/max(denominator,1e-8) if raw is not None else sup.new_zeros(())
                    loss=sup+rec_loss+coefficient*kd
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
                    loss.backward();batch_ctc+=float(sup.detach());batch_rec+=float(rec_loss.detach());batch_kd+=float(kd.detach())
                norm=torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);opt.step();sched.step();step+=1;exposures+=count;seen+=count
                for k,v in [('ctc_loss',batch_ctc),('kd_loss',batch_kd),('reconstruction_loss',batch_rec)]:totals[k]+=v*count
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,ctc_loss=batch_ctc,kd_loss=batch_kd,reconstruction_loss=batch_rec,kd_coefficient=coefficient,grad_norm=float(norm),lr=opt.param_groups[0]['lr']))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,sample_order_sha256=order.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            model.eval();result=evaluate(model,dec,a.shape,'lr',out/'last-dev-predictions.jsonl');metric=dict(accuracy=result['accuracy_percent']/100,cer=result['cer_percent']/100,samples=837)
            improved=metric['accuracy']>best;best=max(best,metric['accuracy']);emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            state=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch,global_step=step,exposures=exposures,best_dev_accuracy=best,config=config,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
            if a.smoke_steps:break
    if teacher is not None:assert digest(teacher)==thash and all(p.grad is None for p in teacher.parameters())
    assert digest(model.recognizer)!=initial_rec
    if not a.smoke_steps:assert step==a.epochs*steps and exposures==len(dataset)*a.epochs
    save(out/'completed.json',dict(method=code,seed=a.seed,epochs=epoch,global_step=step,exposures=exposures,smoke=bool(a.smoke_steps),student_updated=digest(model)!=initial,teacher_unchanged=True if teacher else None,parameters=sum(p.numel() for p in params),last=metric))

if __name__=='__main__':main()
