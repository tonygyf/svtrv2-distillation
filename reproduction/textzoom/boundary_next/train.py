"""Retain the final SAFM+LSK+Reverse; test an extra early-stage residual adapter."""
import argparse,hashlib,json,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.train import digest,sequence_kd
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.transfer_control import kd_schedule
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.staged_aux.quality import phase_for
from reproduction.textzoom.order_controls.quality import auxiliary_input,balanced_schedule


from reproduction.textzoom.domain_transfer.train import supervised_loss
from .model import NeckRecognizer
from .render import render,FONT
from reproduction.textzoom.early_neck.train import source_hashes as original_hashes

OUT=ROOT/'reproduction/results/textzoom/two-routes-next'

def source_hashes():
    values=original_hashes()
    values.update({str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'reproduction/textzoom/boundary_next').glob('*.py')})
    values[str(FONT.relative_to(ROOT))]=sha(FONT)
    return values

def code_for(course):return 'Order-'+{'forward':'Forward','reverse':'Reverse','mr':'MR','mixed':'Mixed'}[course]


def main():
    p=argparse.ArgumentParser();p.add_argument('--course',choices=['reverse'],default='reverse');p.add_argument('--method',choices=['boundary','control'],required=True)
    p.add_argument('--stage-epoch',type=int,choices=[1,11,21],default=None)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0)
    a=p.parse_args()
    if a.stage_epoch and not a.smoke_steps:raise ValueError('Phase override is diagnostic only')
    calibration=read(ROOT/'reproduction/results/textzoom/staged-aux/mr-calibration.json');fraction=calibration['selected_fraction']
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    if not a.smoke_steps:assert read(OUT/'protocol.json')['boundary_source_sha256']==source_hashes(), 'Frozen source changed'
    model,objective,decoder,cfg=official_components();initial_base=digest(model);model=NeckRecognizer(model,a.method,a.seed).cuda();initial=digest(model);parameters=tuple(model.parameters())
    teacher=None;thash=None;cache={};cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
    data=OfficialPairs('train',seed=a.seed);sampler=GeometryBatchSampler(data.items,a.seed)
    ids=[f"{split}/{r['index']:09d}" for split,r in data.items]
    lookup,table=balanced_schedule(ids,a.seed) if a.course=='mixed' else ({},None)
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    batches=len(sampler);assert batches==130
    opt,scheduler=optimizer_for(model,cfg,30,batches);code='Boundary-'+a.method
    files=list((ROOT/'reproduction/textzoom/order_controls').glob('*.py'))+list((ROOT/'reproduction/textzoom/staged_aux').glob('*.py'))+list((ROOT/'reproduction/textzoom/domain_transfer').glob('*.py'))+[ROOT/'reproduction/textzoom/geometry/model.py']+list((ROOT/'reproduction/textzoom/aligned').glob('*.py'))
    config=vars(a)|dict(method=code,epochs=30,batch_size=128,train_samples=16522,dev_samples=837,student_initial_sha256=initial,teacher_initial_sha256=thash,
        official_loss=cfg['Loss'],official_optimizer=cfg['Optimizer'],official_scheduler=cfg['LRScheduler'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        geometry='official MSR from native LR ratio; no minimum-width override',inference='Tiny -> SAFM64+LSK64 -> original decoder; training-only boundary head; LR only deployment',
        augmentation='unchanged official PARSeq on real LR primary input; no synthetic replacement',
        auxiliary_course=a.course,
        assignment_sha256=hashlib.sha256(table.tobytes()).hexdigest() if table is not None else None,
        training_sample_ids_sha256=hashlib.sha256(('\n'.join(ids)).encode()).hexdigest(),
        exposure_contract='reverse/mixed: every image HR10/MR10/LR10; mr: MR30; main real LR30; private quality RNG',
        mr_fraction=fraction,mr_calibration_sha256=sha(ROOT/'reproduction/results/textzoom/staged-aux/mr-calibration.json'),
        primary_supervised_weight=.5,auxiliary_supervised_weight=.5,auxiliary_weighted_steps=1950.,
        branch='single shared recognizer; real LR primary every step; constant .5 supervised weight for each view; no KD; auxiliary image follows fixed Reverse schedule',
        budget='3900 optimizer steps; three supervised views per step in both arms; same synthetic images/weight; extra data and FLOPs versus retained Reverse disclosed',
        KD='disabled; supervised order controls only',
        selection='fixed Last primary; earliest strict maximum dev word accuracy Best auxiliary; no test inference',
        source_sha256=source_hashes(),initialization_base_sha256=initial_base,neck_parameters=sum(p.numel() for p in model.neck.parameters()),boundary_parameters=sum(p.numel() for p in model.boundary_head.parameters()),synthetic_weight=.25,boundary_weight=.1 if a.method=='boundary' else 0.,synthetic_source='same train transcripts rendered with known occurrence centers; no HR pseudo-boundaries',data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'))
    if (out/'config.json').exists():assert read(out/'config.json')==config,'Source/config mismatch'
    else:save(out/'config.json',config)
    if (out/'completed.json').exists():return
    start=1;step=exposures=0;best=-1.
    if (out/'last.pth').exists():
        s=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(s['state_dict']);opt.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler'])
        start=s['epoch']+1;step=s['global_step'];exposures=s['exposures'];best=s['best_dev_accuracy']
        torch.set_rng_state(s['rng_torch']);torch.cuda.set_rng_state_all(s['rng_cuda']);random.setstate(s['rng_python']);np.random.set_state(s['rng_numpy']);del s
        path=out/'events.jsonl';path.write_text(''.join(x+'\n' for x in path.read_text().splitlines() if json.loads(x)['epoch']<start))
    with (out/'events.jsonl').open('a',buffering=1) as stream:
        def emit(x):stream.write(json.dumps(x,allow_nan=False)+'\n');print(json.dumps(x,allow_nan=False),flush=True)
        for epoch in range(start,31):
            data.epoch=epoch;sampler.seed=a.seed+epoch
            loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(a.seed+epoch))
            rng=torch.Generator(device='cuda').manual_seed(a.seed+epoch)
            model.train();begin=time.monotonic();seen=synthetic_count=0;domain_counts={'HR':0,'MR':0,'LR':0};order=hashlib.sha256();input_hash=hashlib.sha256();aux_hash=hashlib.sha256();synthetic_hash=hashlib.sha256();invalid=[];fallback=0
            totals={k:0. for k in ['ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','kd_loss','kd_coefficient','synthetic_loss','boundary_loss']}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);token_count=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                opt.zero_grad(set_to_none=True);prepared=[];denominator=0.
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());fallback+=g['augmentation_fallback']
                    x=g['lr'].cuda();hr=g['hr'].cuda();raw=w=None
                    input_hash.update(x.detach().cpu().numpy().tobytes())
                    if teacher is not None:
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(hr)
                        raw=cache.pop('logits');w,_=reliability(raw,g['word'],decoder.character,'confidence');denominator+=float(w.sum())
                    prepared.append((g,x,hr,raw,w))
                coefficient=0.
                values={k:0. for k in totals};share=.5
                for g,x,hr,raw,w in prepared:
                    labels=[v.cuda() for v in g['labels']]
                    pred,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,token_count)
                    logits=pred['ctc_pred'];target=labels[-2];lengths=labels[-1]
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device='cuda')[None,:]<lengths[:,None]-1)).sum(1)
                    invalid.extend(key for key,bad in zip(g['id'],((lengths+repeats)>logits.shape[1]).tolist()) if bad)
                    kd=(sequence_kd(logits,raw,4,rng,reduction='none')*w).sum()/max(denominator,1e-12) if raw is not None else sup.new_zeros(())
                    loss=share*sup+coefficient*kd
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite main loss')
                    loss.backward()
                    values['ctc_loss']+=float(ctc.detach());values['sgm_loss']+=float(sgm.detach());values['supervised_loss']+=float(sup.detach());values['kd_loss']+=float(kd.detach())
                    aux_input,counts,aux_domain=auxiliary_input(hr,x,a.stage_epoch or epoch,fraction,a.course,g['id'],lookup,table)
                    for key,value in counts.items():domain_counts[key]+=value
                    aux_hash.update(aux_input.detach().cpu().numpy().tobytes())
                    _,aux,_,_=supervised_loss(model,objective,cfg,aux_input,labels,n,token_count)
                    if not torch.isfinite(aux):raise FloatingPointError('Nonfinite auxiliary loss')
                    (share*aux).backward();values['auxiliary_supervised_loss']+=float(aux.detach())
                    synthetic,boundaries=render(g['word'],g['id'],tuple(x.shape[-2:]),a.seed,epoch)
                    synthetic_hash.update(synthetic.numpy().tobytes());synthetic=synthetic.cuda();boundaries=boundaries.cuda()
                    model.compute_boundary=True
                    try:
                        _,synthetic_sup,_,_=supervised_loss(model,objective,cfg,synthetic,labels,n,token_count)
                        boundary_logits=model.boundary_logits
                        assert boundary_logits.shape==boundaries.shape
                        boundary_loss=torch.nn.functional.binary_cross_entropy_with_logits(boundary_logits.float(),boundaries)*len(x)/n
                        extra=.25*synthetic_sup+(.1 if a.method=='boundary' else 0.)*boundary_loss
                        if not torch.isfinite(extra):raise FloatingPointError('Nonfinite synthetic/boundary loss')
                        extra.backward()
                        values['synthetic_loss']+=float(synthetic_sup.detach());values['boundary_loss']+=float(boundary_loss.detach())
                    finally:model.compute_boundary=False;model.boundary_logits=None

                norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True);opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                values['kd_coefficient']=coefficient
                for k,v in values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,phase=phase_for(a.stage_epoch or epoch),auxiliary_domain=aux_domain,primary_weight=.5,auxiliary_weight=.5,grad_norm=float(norm),neck_grad_norm=sum(float(p.grad.float().square().sum()) for p in model.neck.parameters() if p.grad is not None)**.5,lr=opt.param_groups[0]['lr'],**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,supervised_views=3*seen,primary_real_lr_samples=seen,primary_weight_sum=.5*seen,auxiliary_weight_sum=.5*seen,phase=phase_for(a.stage_epoch or epoch),auxiliary_domain=aux_domain,auxiliary_domain_counts=domain_counts,auxiliary_input_sha256=aux_hash.hexdigest(),synthetic_samples=seen,synthetic_input_sha256=synthetic_hash.hexdigest(),augmentation_fallback=fallback,infeasible_ids=invalid,sample_order_sha256=order.hexdigest(),augmented_input_sha256=input_hash.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            metric=evaluate(model,decoder,dev,out/'last-dev-predictions.jsonl');improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
            emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            payload=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=step,exposures=exposures,best_dev_accuracy=best,config=config,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            if a.smoke_steps:break
    assert source_hashes()==config['source_sha256'], 'Source changed during training'
    if teacher is not None:assert digest(teacher)==thash and all(p.grad is None for p in teacher.parameters())
    assert digest(model)!=initial
    if not a.smoke_steps:assert step==3900 and exposures==495660
    save(out/'completed.json',dict(method=code,seed=a.seed,epochs=epoch,global_step=step,exposures=exposures,supervised_views=3*exposures,primary_real_lr_samples=exposures,primary_weighted_steps=.5*step,auxiliary_weighted_steps=.5*step,smoke=bool(a.smoke_steps),teacher_unchanged=True if teacher is not None else None,student_updated=True,last=metric,neck_parameters=config['neck_parameters'],training_parameters=sum(p.numel() for p in parameters),inference_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith(('base.decoder.gtc_decoder.','boundary_head.')))))
if __name__=='__main__':main()
