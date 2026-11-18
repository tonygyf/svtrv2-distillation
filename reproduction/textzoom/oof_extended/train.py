"""Frozen Base/Tiny HR teacher on matched, historical quality curricula."""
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
from reproduction.textzoom.evaluate import decode_logits
from reproduction.analysis.blank_audit.core import score
from reproduction.textzoom.oof.data import FoldPairs
from reproduction.textzoom.oof.split import OUT, SEEDS
from reproduction.textzoom.visual_next.model import NeckRecognizer as SelectiveNeck
from reproduction.textzoom.fused_necks.model import NeckRecognizer as FusedNeck
from reproduction.textzoom.late_dyt.model import LateDyTRecognizer
from .plan import OUT as EXTENDED, ARMS
from reproduction.textzoom.staged_aux.quality import phase_for
from reproduction.textzoom.order_controls.quality import auxiliary_input,balanced_schedule
from reproduction.textzoom.endpoint_controls.quality import auxiliary_input as endpoint_input


from reproduction.textzoom.domain_transfer.train import supervised_loss

def code_for(course,teacher):
    return 'KD-'+{'reverse':'Reverse','forward':'S1','hr-mr-hr':'HMH'}[course]+'-'+teacher.title()

def course_input(hr,lr,epoch,fraction,course,ids):
    fn=endpoint_input if course=='hr-mr-hr' else auxiliary_input
    return fn(hr,lr,epoch,fraction,course,ids,{},None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--course',choices=['forward','reverse','hr-mr-hr'],required=True)
    p.add_argument('--teacher',choices=['none','tiny','base'],default='base')
    p.add_argument('--stage-epoch',type=int,choices=[1,11,21],default=None)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    a=p.parse_args()
    assert a.course=='reverse' and a.teacher=='none' and a.seed==SEEDS[a.fold]
    curriculum=a.arm in ('safm','lsk','safm-lsk')
    single=a.arm=='late-dyt'
    if a.stage_epoch and not a.smoke_steps:raise ValueError('Phase override is diagnostic only')
    calibration=read(OUT/f'mr-fold{a.fold}.json') if curriculum else None
    if calibration:
        assert calibration['fold']==a.fold and calibration['folds_sha256']==sha(OUT/'folds.json')
    fraction=calibration['selected_fraction'] if calibration else None
    assert sha(OUT/'folds.json')==read(EXTENDED/'protocol.json')['folds_sha256']
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,objective,decoder,cfg=official_components()
    original_digest=digest(model)
    if a.arm in ('safm','lsk'):
        model=SelectiveNeck(model,'safm_reverse' if a.arm=='safm' else 'lsk',a.seed)
    elif a.arm=='safm-lsk':
        model=FusedNeck(model,'safm_lsk',a.seed)
    elif single:
        model=LateDyTRecognizer(model,'dyt',a.seed)
    model=model.cuda();initial=digest(model);parameters=tuple(model.parameters())
    data=FoldPairs(a.fold,True,seed=a.seed);sampler=GeometryBatchSampler(data.items,a.seed)
    ids=[f"{split}/{r['index']:09d}" for split,r in data.items]
    lookup,table={},None
    dev=DataLoader(FoldPairs(a.fold,False,seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    batches=len(sampler)
    opt,scheduler=optimizer_for(model,cfg,30,batches);code=a.arm
    files=[ROOT/'reproduction/textzoom/base_curriculum/train.py',ROOT/'reproduction/textzoom/train.py',ROOT/'reproduction/textzoom/reliability.py',ROOT/'reproduction/common.py']+list((ROOT/'reproduction/textzoom/endpoint_controls').glob('*.py'))+list((ROOT/'reproduction/textzoom/order_controls').glob('*.py'))+list((ROOT/'reproduction/textzoom/staged_aux').glob('*.py'))+list((ROOT/'reproduction/textzoom/domain_transfer').glob('*.py'))+[ROOT/'reproduction/textzoom/geometry/model.py']+list((ROOT/'reproduction/textzoom/aligned').glob('*.py'))
    config=vars(a)|dict(method=code,epochs=30,batch_size=128,train_samples=len(data),holdout_samples=len(dev.dataset),student_initial_sha256=initial,pretrained_base_sha256=original_digest,
        official_loss=cfg['Loss'],official_optimizer=cfg['Optimizer'],official_scheduler=cfg['LRScheduler'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        geometry='official MSR from native LR ratio; no minimum-width override',inference='LR only; modified by arm except fixed dual-view supervision arms',
        augmentation='unchanged official PARSeq on real LR primary input; no synthetic replacement',
        auxiliary_course='reverse' if curriculum else {'dual-hr':'fixed HR','dual-lr':'same LR twice','late-dyt':'none'}[a.arm],
        assignment_sha256=hashlib.sha256(table.tobytes()).hexdigest() if table is not None else None,
        training_sample_ids_sha256=hashlib.sha256(('\n'.join(ids)).encode()).hexdigest(),
        exposure_contract='Every arm sees each train LR image once as primary per epoch; extra views depend on arm',
        mr_fraction=fraction,mr_calibration_sha256=sha(OUT/f'mr-fold{a.fold}.json') if calibration else None,
        primary_supervised_weight=1. if single else .5,auxiliary_supervised_weight=0. if single else .5,
        branch='real LR primary; when present auxiliary uses same student with 0.5 weight',
        budget='30 epochs, fold-matched optimizer steps; auxiliary doubles supervised views, LR duplicate controls extra forwards/labels; no claim equal FLOPs to single-view',
        KD='disabled',
        
        selection='fixed epoch30 Last; fold held out until final prediction; no official Test or old Dev monitoring',folds_sha256=sha(OUT/'folds.json'),
        source_sha256=read(EXTENDED/'protocol.json')['source_sha256'],data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'))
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
            aux_domain=None
            totals={k:0. for k in ['ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','kd_loss','kd_coefficient','teacher_correct_fraction','teacher_weight_mean']}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);token_count=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                if single:
                    model.replacement.blend.fill_(min(1.,step/780))
                opt.zero_grad(set_to_none=True);prepared=[];denominator=0.;teacher_correct=0.
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());fallback+=g['augmentation_fallback']
                    x=g['lr'].cuda();hr=g['hr'].cuda();raw=w=None
                    input_hash.update(x.detach().cpu().numpy().tobytes())
                    prepared.append((g,x,hr,raw,w))
                coefficient=0.
                values={k:0. for k in totals};share=1. if single else .5
                for g,x,hr,raw,w in prepared:
                    labels=[v.cuda() for v in g['labels']]
                    pred,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,token_count)
                    logits=pred['ctc_pred'];target=labels[-2];lengths=labels[-1]
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device='cuda')[None,:]<lengths[:,None]-1)).sum(1)
                    invalid.extend(key for key,bad in zip(g['id'],((lengths+repeats)>logits.shape[1]).tolist()) if bad)
                    loss=share*sup
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite main loss')
                    loss.backward()
                    values['ctc_loss']+=float(ctc.detach());values['sgm_loss']+=float(sgm.detach());values['supervised_loss']+=float(sup.detach())
                    if not single:
                        if curriculum:
                            aux_input,counts,aux_domain=course_input(hr,x,epoch,fraction,a.course,g['id'])
                        else:
                            aux_domain='HR' if a.arm=='dual-hr' else 'LR'
                            aux_input=hr if aux_domain=='HR' else x
                            counts={aux_domain:len(x)}
                        for key,value in counts.items():domain_counts[key]+=value
                        aux_hash.update(aux_input.detach().cpu().numpy().tobytes())
                        _,aux,_,_=supervised_loss(model,objective,cfg,aux_input,labels,n,token_count)
                        if not torch.isfinite(aux):raise FloatingPointError('Nonfinite auxiliary loss')
                        (share*aux).backward();values['auxiliary_supervised_loss']+=float(aux.detach())
                norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True);opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                values['kd_coefficient']=coefficient
                values['teacher_correct_fraction']=teacher_correct/n
                values['teacher_weight_mean']=denominator/n
                for k,v in values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,phase=phase_for(a.stage_epoch or epoch),auxiliary_domain=aux_domain,primary_weight=share,auxiliary_weight=1-share,grad_norm=float(norm),lr=opt.param_groups[0]['lr'],**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,supervised_views=(1 if single else 2)*seen,primary_real_lr_samples=seen,primary_weight_sum=share*seen,auxiliary_weight_sum=(1-share)*seen,phase=phase_for(a.stage_epoch or epoch),auxiliary_domain=aux_domain,auxiliary_domain_counts=domain_counts,auxiliary_input_sha256=aux_hash.hexdigest(),synthetic_samples=synthetic_count,augmentation_fallback=fallback,infeasible_ids=invalid,sample_order_sha256=order.hexdigest(),augmented_input_sha256=input_hash.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            payload=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,
                global_step=step,exposures=exposures,best_dev_accuracy=best,config=config,rng_torch=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            path=out/'last.pth';tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            emit(dict(event='epoch_end',epoch=epoch,step=step,epoch_seconds=time.monotonic()-begin))
            if a.smoke_steps:break
    if not a.smoke_steps:
        model.eval()
        rows=[]
        with torch.inference_mode():
            for groups in dev:
                for g in groups:
                    preds=decode_logits(model(g['lr'].cuda()),decoder.character)
                    for key,truth,pred in zip(g['id'],g['word'],preds,strict=True):
                        rows.append(score(key,truth,pred))
        assert len(rows)==len({r['sample_id'] for r in rows})==len(dev.dataset)
        tmp=out/'heldout.tmp'
        tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        tmp.replace(out/'heldout.jsonl')
    assert digest(model)!=initial
    if not a.smoke_steps:assert step==30*batches and exposures==30*len(data)
    save(out/'completed.json',dict(method=code,seed=a.seed,teacher=a.teacher,epochs=epoch,global_step=step,exposures=exposures,supervised_views=(1 if single else 2)*exposures,primary_real_lr_samples=exposures,primary_weighted_steps=(1 if single else .5)*step,auxiliary_weighted_steps=(0 if single else .5)*step,smoke=bool(a.smoke_steps),student_updated=True,fold=a.fold,holdout=len(dev.dataset),training_parameters=sum(p.numel() for p in parameters),inference_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('decoder.gtc_decoder.'))))
if __name__=='__main__':main()
