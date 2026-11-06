"""Matched APCRD attribution policies; historical trainers remain frozen."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT, ctc_model, seed_everything
from reproduction.textzoom.data import Pairs, normalize
from reproduction.textzoom.train import digest, encode, ctc, sequence_kd, validate
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.reliability import reliability, weighted_mean
from reproduction.textzoom.e3_pilot import save, read, sha
from reproduction.textzoom.transfer_control import (
    kd_schedule, flatten, blend_gradients, install_gradient, StudentMonitor,
)


POLICIES = ('supervised','e3b','progressive','capped','adaptive')
CODES = dict(supervised='APCRD-E1',e3b='APCRD-E3B',progressive='APCRD-Schedule',capped='APCRD-Cap',adaptive='APCRD-Full')

def schedule(policy,*args):
    return kd_schedule('adaptive' if policy=='capped' else policy,*args)

def controlled_gradients(gc,gk,coefficient,policy,ratio):
    update,metrics=blend_gradients(gc,gk,coefficient,policy=='adaptive',ratio)
    if policy=='capped':
        scale=min(1.,ratio*metrics['ctc_grad_norm']/max(metrics['kd_grad_norm'],1e-20))
        update=gc+coefficient*scale*gk
        metrics.update(gradient_balance=scale,effective_kd_scale=coefficient*scale,kd_update_norm=coefficient*scale*metrics['kd_grad_norm'])
    return update,metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--policy',choices=POLICIES,default='adaptive')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--phases',type=lambda x:[int(v) for v in x.split(',')],default=[5,10,10,5])
    parser.add_argument('--kd-max',type=float,default=1.)
    parser.add_argument('--gradient-ratio',type=float,default=1.)
    parser.add_argument('--probe-every',type=int,default=10)
    parser.add_argument('--output',required=True)
    parser.add_argument('--smoke-steps',type=int,default=0)
    parser.add_argument('--smoke-stage',choices=['warmup','transfer'],default='warmup')
    args=parser.parse_args()
    if len(args.phases)!=4 or any(v<1 for v in args.phases) or not 0<=args.kd_max<=1 or args.gradient_ratio<=0 or args.probe_every<1:
        raise ValueError('Invalid transfer configuration')
    if args.policy in ['progressive','capped','adaptive'] and not args.smoke_steps and sum(args.phases)!=args.epochs:
        raise ValueError('Phase lengths must sum to the full epoch budget')
    if not args.smoke_steps and args.smoke_stage!='warmup':
        raise ValueError('Stage override is reserved for a diagnostic short run')
    seed_everything(args.seed)
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda()
    parameters=tuple(model.parameters());initial=digest(model)
    assert all(p.requires_grad for p in parameters) and len(parameters)==174
    teacher=None;teacher_hash=None;teacher_logits={}
    cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all()
    if args.policy!='supervised':
        teacher,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth')
        teacher=teacher.cuda().eval().requires_grad_(False);teacher_hash=digest(teacher)
        teacher.decoder.fc.register_forward_hook(lambda m,i,o:teacher_logits.update(value=o.detach()))
        torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state_all(gpu_rng)
    train=Pairs('train');dev=DataLoader(Pairs('dev'),batch_size=128,shuffle=False,num_workers=4)
    batches=math.ceil(len(train)/128)
    schedule_offset=sum(args.phases[:2])*batches if args.smoke_stage=='transfer' else 0
    optimizer=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=.05)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs*batches)
    method=CODES[args.policy]
    config=vars(args)|{'method':method,'student_initial_sha256':initial,'teacher_state_sha256':teacher_hash,
        'train_samples':len(train),'dev_samples':len(dev.dataset),'batch_size':128,'lr':1e-4,'weight_decay':.05,
        'student_input':'actual paired LR at every update','teacher_input':'paired HR, original frozen Tiny',
        'input_protocol':'RGB bicubic 32x128 [-1,1]','KD':'unchanged E3-B confidence-weighted K4 MC CTC transcript CE',
        'adaptive_update':'CTC-priority projection of conflicting KD gradients, then KD norm capped at gradient_ratio * CTC norm',
        'monitor':'training CTC/word accuracy EMA; validation never controls the scheduler',
        'loss_reference':'CTC + scheduled KD; for adaptive policy this scalar is descriptive, not the projected update objective',
        'selection':'fixedLast primary; earliest maximum dev word accuracy Best supplemental',
        'source_sha256':{n:sha(ROOT/'reproduction/textzoom'/n) for n in ['train_attribution.py','transfer_control.py','train.py','reliability.py']}}
    if (out/'config.json').exists():
        assert read(out/'config.json')==config,'Resume configuration/source mismatch'
    else:save(out/'config.json',config)
    if (out/'completed.json').exists():
        print('ALREADY_COMPLETE',out,flush=True);return
    monitor=StudentMonitor();start=1;step=0;exposures=0;best=-1.;boundary_hashes={}
    if (out/'last.pth').exists():
        checkpoint=torch.load(out/'last.pth',map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['state_dict']);optimizer.load_state_dict(checkpoint['optimizer']);scheduler.load_state_dict(checkpoint['scheduler'])
        start=checkpoint['epoch']+1;step=checkpoint['global_step'];exposures=checkpoint['exposures'];best=checkpoint['best_dev_accuracy']
        monitor.load_state_dict(checkpoint['student_monitor']);boundary_hashes=checkpoint['boundary_hashes']
        torch.set_rng_state(checkpoint['rng_torch']);torch.cuda.set_rng_state_all(checkpoint['rng_cuda'])
        random.setstate(checkpoint['rng_python']);np.random.set_state(checkpoint['rng_numpy'])
        path=out/'events.jsonl'
        if path.exists():
            retained=[]
            for line in path.read_text().splitlines():
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                if r.get('epoch',0)<start:retained.append(line)
            path.write_text('\n'.join(retained)+'\n')
        del checkpoint
    log=(out/'events.jsonl').open('a',buffering=1)
    def emit(row):
        log.write(json.dumps(row,allow_nan=False)+'\n');print(json.dumps(row,allow_nan=False),flush=True)
    boundaries=set(np.cumsum(args.phases).tolist())
    for epoch in range(start,args.epochs+1):
        generator=torch.Generator().manual_seed(args.seed+epoch)
        sample_rng=torch.Generator(device='cuda').manual_seed(args.seed+epoch)
        loader=DataLoader(train,batch_size=128,shuffle=True,generator=generator,num_workers=4,persistent_workers=True)
        model.train();beg=time.monotonic();weight_values=[];totals={};measurements=0;seen=0;train_correct=0;teacher_correct=0
        phase=schedule(args.policy,step+schedule_offset,batches,args.phases,args.kd_max)[1]
        order=hashlib.sha256();rng_start=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
        emit({'event':'phase','cuda_rng_sha256':rng_start,'epoch':epoch,'step':step,'transfer_phase':phase,'student_input':'lr','teacher_input':'hr'})
        for batch_index,batch in enumerate(loader):
            order.update(('\n'.join(batch['id'])+'\n').encode())
            labels,lengths=encode(batch['train_label'],decode.character,'cuda')
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(batch['lr'].cuda())
            supervised=ctc(logits,labels,lengths).mean();kd=supervised.new_zeros(())
            raw_kd=kd;weights=supervised.new_ones(len(logits))
            if teacher is not None:
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(batch['hr'].cuda())
                raw=teacher_logits.pop('value')
                values=sequence_kd(logits,raw,4,sample_rng,reduction='none')
                weights,correct=reliability(raw,batch['word'],decode.character,'confidence')
                kd=weighted_mean(values,weights);raw_kd=values.mean();teacher_correct+=int(correct.sum())
                weight_values.append(weights.detach().cpu())
            coefficient,phase=schedule(args.policy,step+schedule_offset,batches,args.phases,args.kd_max)
            reference=supervised+coefficient*kd
            if not torch.isfinite(reference):raise FloatingPointError('Nonfinite transfer loss')
            probe=args.policy in ['adaptive','capped'] or (step+1)%args.probe_every==0 or bool(args.smoke_steps)
            metrics={}
            if teacher is not None and probe:
                gc=flatten(torch.autograd.grad(supervised,parameters,retain_graph=True))
                gk=flatten(torch.autograd.grad(kd,parameters,retain_graph=coefficient==0 or args.policy not in ['adaptive','capped']))
                update,metrics=controlled_gradients(gc,gk,coefficient,args.policy,args.gradient_ratio)
                if coefficient==0:supervised.backward()
                elif args.policy in ['adaptive','capped']:install_gradient(parameters,update)
                else:reference.backward()
                del gc,gk,update
            else:
                reference.backward()
                if probe:
                    norm=flatten([p.grad for p in parameters]).norm().item()
                    metrics={'ctc_grad_norm':norm,'kd_grad_norm':0.,'gradient_cosine_before':0.,'gradient_cosine_after':0.,'gradient_conflict':0.,'gradient_balance':1.,'effective_kd_scale':0.,'kd_update_norm':0.}
            norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True)
            optimizer.step();scheduler.step();step+=1;exposures+=len(logits);seen+=len(logits)
            correct_count=sum(normalize(p)==normalize(g) for p,g in zip(decode_logits(logits.detach(),decode.character),batch['word']))
            train_correct+=correct_count
            state=monitor.update(float(supervised.detach()),correct_count/len(logits))
            if metrics:
                measurements+=1
                for key,value in metrics.items():totals[key]=totals.get(key,0.)+value
            for key,value in [('ctc_loss',supervised),('kd_loss',kd),('raw_kd_loss',raw_kd)]:
                totals[key]=totals.get(key,0.)+float(value.detach())*len(logits)
            totals['kd_schedule_sum']=totals.get('kd_schedule_sum',0.)+coefficient
            if step%10==0 or args.smoke_steps:
                emit({'event':'train','epoch':epoch,'step':step,'transfer_phase':phase,'ctc_loss':float(supervised.detach()),
                    'kd_loss':float(kd.detach()),'raw_kd_loss':float(raw_kd.detach()),'loss_reference':float(reference.detach()),
                    'kd_coefficient':coefficient,'teacher_weight_mean':float(weights.mean()),'lr':optimizer.param_groups[0]['lr'],
                    'grad_norm':float(norm),**state,**metrics})
            if args.smoke_steps and batch_index+1>=args.smoke_steps:break
        epoch_stats={key:value/(seen if key in ['ctc_loss','kd_loss','raw_kd_loss'] else (batch_index+1) if key=='kd_schedule_sum' else measurements) for key,value in totals.items()}
        if weight_values:
            w=torch.cat(weight_values)
            epoch_stats.update(teacher_weight_quantiles=w.quantile(torch.tensor([0.,.1,.5,.9,1.])).tolist(),teacher_weight_histogram=torch.histc(w,bins=10,min=0,max=1).int().tolist(),teacher_weight_mean=float(w.mean()),teacher_correct_fraction=teacher_correct/seen)
        emit({'event':'transfer_epoch','epoch':epoch,'step':step,'samples':seen,'train_word_accuracy':train_correct/seen,'gradient_measurements':measurements,'sample_order_sha256':order.hexdigest(),**epoch_stats})
        metric=validate(model,decode,dev,'lr',compute_cer=True);improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
        emit({'event':'validation','epoch':epoch,'step':step,'metrics':metric,'epoch_seconds':time.monotonic()-beg})
        if epoch in boundaries:
            boundary_hashes[str(epoch)]=digest(model)
            if teacher is not None:assert digest(teacher)==teacher_hash and all(p.grad is None for p in teacher.parameters())
        payload={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'global_step':step,
            'best_dev_accuracy':best,'exposures':exposures,'config':config,'student_monitor':monitor.state_dict(),'boundary_hashes':boundary_hashes,
            'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        if epoch in boundaries:
            path=out/f'stage-end-epoch{epoch}.pth';tmp=path.with_suffix('.tmp')
            torch.save({'state_dict':model.state_dict(),'epoch':epoch,'global_step':step,'student_monitor':monitor.state_dict()},tmp);tmp.replace(path)
        for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
            tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
    if teacher is not None:assert digest(teacher)==teacher_hash and all(p.grad is None for p in teacher.parameters())
    assert all(torch.isfinite(x).all() for x in model.state_dict().values())
    if not args.smoke_steps:
        assert step==args.epochs*batches and exposures==len(train)*args.epochs and len(optimizer.state)==174
        assert all(int(value['step'])==step for value in optimizer.state.values())
    save(out/'completed.json',{'method':method,'policy':args.policy,'seed':args.seed,'epochs':args.epochs,'global_step':step,'smoke':bool(args.smoke_steps),
        'exposures':exposures,'student_updated':digest(model)!=initial,'student_initial_sha256':initial,'teacher_present':teacher is not None,'teacher_unchanged':True if teacher is not None else None,
        'teacher_state_sha256':teacher_hash,'optimizer_tensors':174,'parameters':sum(p.numel() for p in parameters),'boundary_hashes':boundary_hashes})
    log.close()


if __name__=='__main__':main()
