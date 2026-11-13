"""Preserve historical KD; transfer the frozen HR teacher CTC length expectation."""
import argparse,hashlib,json,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.train import digest
from reproduction.textzoom.moment_kd.loss import sequence_terms,moment_terms,gradient_metrics
from reproduction.textzoom.aligned.components import flat_grad
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.transfer_control import kd_schedule
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.staged_aux.quality import phase_for
from reproduction.textzoom.order_controls.quality import auxiliary_input,balanced_schedule
from reproduction.textzoom.endpoint_controls.quality import auxiliary_input as endpoint_input


from reproduction.textzoom.domain_transfer.train import supervised_loss

def code_for(course,teacher):
    return 'Moment-Reverse-Base'

def course_input(hr,lr,epoch,fraction,course,ids):
    fn=endpoint_input if course=='hr-mr-hr' else auxiliary_input
    return fn(hr,lr,epoch,fraction,course,ids,{},None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--course',choices=['forward','reverse','hr-mr-hr'],required=True)
    p.add_argument('--teacher',choices=['none','tiny','base'],default='base')
    p.add_argument('--stage-epoch',type=int,choices=[1,11,21],default=None)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--loss-mode',choices=['historical','moment'],default='moment')
    p.add_argument('--scale-file',default='reproduction/results/textzoom/moment-kd/calibration.json')
    a=p.parse_args()
    assert a.course=='reverse' and a.teacher=='base','Only the registered Reverse/Base intervention is authorized'
    calibration=read(ROOT/a.scale_file) if a.loss_mode=='moment' else dict(beta=1.,gamma=0.)
    beta,gamma=calibration['beta'],calibration['gamma']
    if a.stage_epoch and not a.smoke_steps:raise ValueError('Phase override is diagnostic only')
    calibration=read(ROOT/'reproduction/results/textzoom/staged-aux/mr-calibration.json');fraction=calibration['selected_fraction']
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,objective,decoder,cfg=official_components();model=model.cuda();initial=digest(model);parameters=tuple(model.parameters())
    shared_parameters=tuple(v for n,v in model.named_parameters() if not n.startswith('decoder.gtc_decoder.'))
    teacher=None;thash=None;cache={};cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
    if a.teacher!='none':
        teacher,_,tdecoder=ctc_model(a.teacher,ROOT/f'weights/{a.teacher}/best.pth')
        assert tdecoder.character==decoder.character,'Teacher/student vocabulary differs'
        teacher=teacher.cuda().eval().requires_grad_(False);thash=digest(teacher)
        teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
        torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
    data=OfficialPairs('train',seed=a.seed);sampler=GeometryBatchSampler(data.items,a.seed)
    ids=[f"{split}/{r['index']:09d}" for split,r in data.items]
    lookup,table={},None
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    batches=len(sampler);assert batches==130
    opt,scheduler=optimizer_for(model,cfg,30,batches);code=code_for(a.course,a.teacher)
    files=[ROOT/'reproduction/textzoom/moment_kd/train.py',ROOT/'reproduction/textzoom/moment_kd/loss.py',ROOT/'reproduction/textzoom/moment_kd/calibrate.py',ROOT/'reproduction/textzoom/length_intervention/loss.py',ROOT/'reproduction/textzoom/length_intervention/calibrate.py',ROOT/'reproduction/textzoom/base_curriculum/train.py',ROOT/'reproduction/textzoom/train.py',ROOT/'reproduction/textzoom/reliability.py',ROOT/'reproduction/common.py']+list((ROOT/'reproduction/textzoom/endpoint_controls').glob('*.py'))+list((ROOT/'reproduction/textzoom/order_controls').glob('*.py'))+list((ROOT/'reproduction/textzoom/staged_aux').glob('*.py'))+list((ROOT/'reproduction/textzoom/domain_transfer').glob('*.py'))+[ROOT/'reproduction/textzoom/geometry/model.py']+list((ROOT/'reproduction/textzoom/aligned').glob('*.py'))
    config=vars(a)|dict(kd_beta=beta,kd_gamma=gamma,calibration_sha256=sha(ROOT/a.scale_file) if a.loss_mode=='moment' else None,gradient_observation='first logical batch of each epoch; old/moment/combined gradients at the same candidate state; not historical B gradient history',method=code,epochs=30,batch_size=128,train_samples=16522,dev_samples=837,student_initial_sha256=initial,teacher_initial_sha256=thash,
        official_loss=cfg['Loss'],official_optimizer=cfg['Optimizer'],official_scheduler=cfg['LRScheduler'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        geometry='official MSR from native LR ratio; no minimum-width override',inference='unmodified official Tiny encoder+RCTC, LR only; no extra parameters',
        augmentation='unchanged official PARSeq on real LR primary input; no synthetic replacement',
        auxiliary_course=a.course,
        assignment_sha256=hashlib.sha256(table.tobytes()).hexdigest() if table is not None else None,
        training_sample_ids_sha256=hashlib.sha256(('\n'.join(ids)).encode()).hexdigest(),
        exposure_contract='reverse/mixed: every image HR10/MR10/LR10; mr: MR30; main real LR30; private quality RNG',
        mr_fraction=fraction,mr_calibration_sha256=sha(ROOT/'reproduction/results/textzoom/staged-aux/mr-calibration.json'),
        primary_supervised_weight=.5,auxiliary_supervised_weight=.5,auxiliary_weighted_steps=1950.,
        branch='single shared recognizer; real LR primary every step; constant .5 supervised weight for each view; only main LR branch distilled',
        budget='3900 optimizer steps; auxiliary doubles supervised views, LR duplicate controls extra forwards/labels; no claim equal FLOPs to single-view',
        KD='beta*(historical K4 length-normalized sequence KD + gamma*SmoothL1(student expected CTC output length, frozen HR teacher expectation)); same confidence weights and warmup; constants calibrated on training gradients only',
        teacher_checkpoint_sha256=sha(ROOT/f'weights/{a.teacher}/best.pth') if teacher is not None else None,
        selection='fixed Last primary; earliest strict maximum dev word accuracy Best auxiliary; no test inference',
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sorted(files)},data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'))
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
            model.train();begin=time.monotonic();seen=synthetic_count=0;domain_counts={'HR':0,'MR':0,'LR':0};order=hashlib.sha256();input_hash=hashlib.sha256();aux_hash=hashlib.sha256();invalid=[];fallback=0
            totals={k:0. for k in ['ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','kd_loss','kd_coefficient','teacher_correct_fraction','teacher_weight_mean','historical_kd_loss','moment_loss','student_expected_length','teacher_expected_length']}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);token_count=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                opt.zero_grad(set_to_none=True);prepared=[];denominator=0.;teacher_correct=0.
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());fallback+=g['augmentation_fallback']
                    x=g['lr'].cuda();hr=g['hr'].cuda();raw=w=None
                    input_hash.update(x.detach().cpu().numpy().tobytes())
                    if teacher is not None:
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(hr)
                        raw=cache.pop('logits');w,correct=reliability(raw,g['word'],decoder.character,'confidence');denominator+=float(w.sum());teacher_correct+=float(correct.sum())
                        assert not teacher.training and not raw.requires_grad and all(v.grad is None for v in teacher.parameters())
                    prepared.append((g,x,hr,raw,w))
                coefficient,_=kd_schedule('e3b' if teacher is not None else 'supervised',step,batches)
                values={k:0. for k in totals};share=.5
                observe=step%batches==0;observed=[None]*4
                for g,x,hr,raw,w in prepared:
                    labels=[v.cuda() for v in g['labels']]
                    pred,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,token_count)
                    logits=pred['ctc_pred'];target=labels[-2];lengths=labels[-1]
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device='cuda')[None,:]<lengths[:,None]-1)).sum(1)
                    invalid.extend(key for key,bad in zip(g['id'],((lengths+repeats)>logits.shape[1]).tolist()) if bad)
                    old_terms,raw_terms,sampling=sequence_terms(logits,raw,4,rng)
                    kd_old=(old_terms*w).sum()/max(denominator,1e-12)
                    moment,student_length,teacher_length=moment_terms(logits,raw)
                    kd_moment=(moment*w).sum()/max(denominator,1e-12)
                    kd=kd_old if a.loss_mode=='historical' else beta*(kd_old+gamma*kd_moment)
                    if observe:
                        for gi,loss_part in enumerate([share*cfg['Loss']['ctc_weight']*ctc,share*sup,kd_old,kd_moment]):
                            vector=flat_grad(loss_part,shared_parameters,retain_graph=True)
                            observed[gi]=vector if observed[gi] is None else observed[gi]+vector
                    values['historical_kd_loss']+=float(kd_old.detach());values['moment_loss']+=float(kd_moment.detach())
                    values['student_expected_length']+=float(student_length.detach().sum())/n
                    values['teacher_expected_length']+=float(teacher_length.detach().sum())/n
                    if a.smoke_steps and raw is not None:
                        gradients=torch.autograd.grad(kd,tuple(model.encoder.parameters()),retain_graph=True,allow_unused=True)
                        kd_norm=sum(float(v.detach().float().square().sum()) for v in gradients if v is not None)**.5
                        assert kd_norm>0 and np.isfinite(kd_norm),'KD does not reach student encoder'
                        emit(dict(event='gradient_check',step=step+1,kd_encoder_grad_norm=kd_norm,student_time_steps=logits.shape[1],teacher_time_steps=raw.shape[1],teacher_frozen=True))
                    loss=share*sup+coefficient*kd
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite main loss')
                    loss.backward()
                    values['ctc_loss']+=float(ctc.detach());values['sgm_loss']+=float(sgm.detach());values['supervised_loss']+=float(sup.detach());values['kd_loss']+=float(kd.detach())
                    aux_input,counts,aux_domain=course_input(hr,x,a.stage_epoch or epoch,fraction,a.course,g['id'])
                    for key,value in counts.items():domain_counts[key]+=value
                    aux_hash.update(aux_input.detach().cpu().numpy().tobytes())
                    _,aux,_,_=supervised_loss(model,objective,cfg,aux_input,labels,n,token_count)
                    if not torch.isfinite(aux):raise FloatingPointError('Nonfinite auxiliary loss')
                    if observe:observed[1]+=flat_grad(share*aux,shared_parameters,retain_graph=True)
                    (share*aux).backward();values['auxiliary_supervised_loss']+=float(aux.detach())
                if observe:
                    emit(dict(event='gradient_diagnostic',epoch=epoch,step=step+1,loss_mode=a.loss_mode,beta=beta,gamma=gamma,kd_coefficient=coefficient,
                        sample_ids=[key for g in groups for key in g['id']],
                        **gradient_metrics(*observed,beta=beta,gamma=gamma,coefficient=coefficient)))
                    del observed
                norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True);opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                values['kd_coefficient']=coefficient
                values['teacher_correct_fraction']=teacher_correct/n
                values['teacher_weight_mean']=denominator/n
                for k,v in values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,phase=phase_for(a.stage_epoch or epoch),auxiliary_domain=aux_domain,primary_weight=.5,auxiliary_weight=.5,grad_norm=float(norm),lr=opt.param_groups[0]['lr'],**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,supervised_views=2*seen,primary_real_lr_samples=seen,primary_weight_sum=.5*seen,auxiliary_weight_sum=.5*seen,phase=phase_for(a.stage_epoch or epoch),auxiliary_domain=aux_domain,auxiliary_domain_counts=domain_counts,auxiliary_input_sha256=aux_hash.hexdigest(),synthetic_samples=synthetic_count,augmentation_fallback=fallback,infeasible_ids=invalid,sample_order_sha256=order.hexdigest(),augmented_input_sha256=input_hash.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            metric=evaluate(model,decoder,dev,out/'last-dev-predictions.jsonl');improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
            emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            payload=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=step,exposures=exposures,best_dev_accuracy=best,config=config,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            if a.smoke_steps:break
    if teacher is not None:assert digest(teacher)==thash and all(p.grad is None for p in teacher.parameters())
    assert digest(model)!=initial
    if not a.smoke_steps:assert step==3900 and exposures==495660
    save(out/'completed.json',dict(method=code,seed=a.seed,teacher=a.teacher,epochs=epoch,global_step=step,exposures=exposures,supervised_views=2*exposures,primary_real_lr_samples=exposures,primary_weighted_steps=.5*step,auxiliary_weighted_steps=.5*step,smoke=bool(a.smoke_steps),teacher_unchanged=True if teacher is not None else None,student_updated=True,last=metric,training_parameters=sum(p.numel() for p in parameters),inference_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('decoder.gtc_decoder.'))))
if __name__=='__main__':main()
