"""Original Tiny/MSR/SGM supervision; only the auxiliary quality assignment changes."""
import argparse,hashlib,json,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,seed_everything
from reproduction.textzoom.train import digest
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.explore70.quality import assign_quality,training_difficulty,auxiliary_view,DOMAINS

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',choices=['rank','shuffle'],required=True);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);p.add_argument('--smoke-epochs',type=int,default=1);a=p.parse_args()
    if a.smoke_epochs!=1 and not a.smoke_steps:raise ValueError('Smoke epochs are diagnostic only')
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,objective,decoder,cfg=official_components();model=model.cuda();initial=digest(model);parameters=tuple(model.parameters())
    data=OfficialPairs('train',seed=a.seed);sampler=GeometryBatchSampler(data.items,a.seed);assert len(sampler)==130
    ids=[f"{split}/{r['index']:09d}" for split,r in data.items];positions={sid:i for i,sid in enumerate(ids)}
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    opt,scheduler=optimizer_for(model,cfg,30,130)
    calibration=ROOT/'reproduction/results/textzoom/staged-aux/mr-calibration.json';fraction=read(calibration)['selected_fraction']
    code='AQ-'+a.policy.title();files=list((ROOT/'reproduction/textzoom/explore70').glob('*.py'))+list((ROOT/'reproduction/textzoom/aligned').glob('*.py'))
    files+=[ROOT/'reproduction/textzoom/domain_transfer/train.py',ROOT/'reproduction/textzoom/staged_aux/quality.py',ROOT/'openrec/losses/__init__.py',ROOT/'openrec/losses/ctc_loss.py']
    config=vars(a)|dict(method=code,epochs=30,batch_size=128,train_samples=16522,dev_samples=837,student_initial_sha256=initial,teacher_initial_sha256=None,
        official_loss=cfg['Loss'],official_optimizer=cfg['Optimizer'],official_scheduler=cfg['LRScheduler'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        geometry='unchanged official MSR, native LR ratio',inference='unchanged official Tiny encoder+RCTC, LR only',
        augmentation='unchanged deterministic PARSeq on primary realLR; auxiliary HR/MR from paired HR and auxiliary LR reuses primary',
        primary_supervised_weight=.5,auxiliary_supervised_weight=.5,mr_fraction=fraction,mr_calibration_sha256=sha(calibration),
        assignment='previous epoch training-only per-ID CTC NLL/target_length; hardest HR, middle MR, easiest LR; shuffle removes score correspondence',
        unknown_difficulty='CTC-infeasible IDs assigned median difficulty; official zero_infinity supervision unchanged; no sample dropped',
        exposure_contract='global HR/MR/LR each165220 over30 epochs, same per-epoch counts for rank/shuffle; per-ID totals not constrained',
        budget='3900 updates,2 supervised forwards plus detached CTC score computation in both policies; no teacher or new loss',
        selection='fixed Last primary; earliest strictly maximal dev word accuracy Best auxiliary; no test access or controller feedback',
        training_sample_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sorted(files)},data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'))
    if (out/'config.json').exists():assert read(out/'config.json')==config,'Config/source mismatch'
    else:save(out/'config.json',config)
    if (out/'completed.json').exists():return
    start=1;step=exposures=0;best=-1.;scores=np.full(len(ids),np.nan);quality_history=[];score_history=[]
    if (out/'last.pth').exists():
        s=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(s['state_dict']);opt.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler'])
        start=s['epoch']+1;step=s['global_step'];exposures=s['exposures'];best=s['best_dev_accuracy'];scores=s['difficulty_scores'];quality_history=s['quality_history'];score_history=s['score_history']
        torch.set_rng_state(s['rng_torch']);torch.cuda.set_rng_state_all(s['rng_cuda']);random.setstate(s['rng_python']);np.random.set_state(s['rng_numpy']);del s
        path=out/'events.jsonl';path.write_text(''.join(line+'\n' for line in path.read_text().splitlines() if json.loads(line)['epoch']<start))
    stop=a.smoke_epochs if a.smoke_steps else 30
    with (out/'events.jsonl').open('a',buffering=1) as stream:
        def emit(row):stream.write(json.dumps(row,allow_nan=False)+'\n');print(json.dumps(row,allow_nan=False),flush=True)
        for epoch in range(start,stop+1):
            assigned=assign_quality(scores,a.seed,epoch,a.policy);new_scores=np.full(len(ids),np.nan);visited=np.zeros(len(ids),dtype=bool)
            data.epoch=epoch;sampler.seed=a.seed+epoch
            loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(a.seed+epoch))
            model.train();begin=time.monotonic();seen=0;invalid=[];fallback=0;order=hashlib.sha256();input_hash=hashlib.sha256();aux_hash=hashlib.sha256();counts={k:0 for k in DOMAINS}
            totals={k:0. for k in ['ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','kd_loss','kd_coefficient']}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);token_count=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups);opt.zero_grad(set_to_none=True)
                values={k:0. for k in totals}
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());fallback+=g['augmentation_fallback'];input_hash.update(g['lr'].numpy().tobytes())
                    x=g['lr'].cuda();hr=g['hr'].cuda();labels=[v.cuda() for v in g['labels']];indices=np.array([positions[sid] for sid in g['id']])
                    assert not visited[indices].any();visited[indices]=True
                    pred,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,token_count)
                    assert pred['ctc_pred'].shape[1]==x.shape[-1]//4,'CTC/MSR time-step mismatch'
                    observed,valid=training_difficulty(pred['ctc_pred'],labels[-2],labels[-1]);new_scores[indices]=observed
                    invalid.extend(sid for sid,ok in zip(g['id'],valid) if not ok)
                    if not torch.isfinite(sup):raise FloatingPointError('Nonfinite main loss')
                    (.5*sup).backward()
                    aux,view_counts=auxiliary_view(hr,x,assigned[indices],fraction);aux_hash.update(aux.detach().cpu().numpy().tobytes())
                    _,aux_loss,_,_=supervised_loss(model,objective,cfg,aux,labels,n,token_count)
                    if not torch.isfinite(aux_loss):raise FloatingPointError('Nonfinite auxiliary loss')
                    (.5*aux_loss).backward()
                    for key,value in view_counts.items():counts[key]+=value
                    for k,v in [('ctc_loss',ctc),('sgm_loss',sgm),('supervised_loss',sup),('auxiliary_supervised_loss',aux_loss)]:values[k]+=float(v.detach())
                norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True)
                if not float(norm)>0:raise AssertionError('Student gradient vanished')
                opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                for k,v in values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,grad_norm=float(norm),lr=opt.param_groups[0]['lr'],**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            if not a.smoke_steps:assert visited.all() and seen==16522 and counts=={k:int((assigned==i).sum()) for i,k in enumerate(DOMAINS)}
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,supervised_views=2*seen,primary_real_lr_samples=seen,primary_weight_sum=.5*seen,auxiliary_weight_sum=.5*seen,
                auxiliary_domain='training-adaptive' if a.policy=='rank' else 'matched-shuffle',auxiliary_domain_counts=counts,assignment_sha256=hashlib.sha256(assigned.tobytes()).hexdigest(),score_source_epoch=epoch-1,
                score_observed=int(np.isfinite(new_scores).sum()),unscored_count=int((~np.isfinite(new_scores)).sum()),infeasible_ids=invalid,augmentation_fallback=fallback,
                sample_order_sha256=order.hexdigest(),augmented_input_sha256=input_hash.hexdigest(),auxiliary_input_sha256=aux_hash.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            scores=new_scores;quality_history.append(assigned);score_history.append(scores.copy())
            np.savez_compressed(out/'quality-trace.npz',sample_ids=np.array(ids),assignments=np.stack(quality_history),scores=np.stack(score_history))
            metric=evaluate(model,decoder,dev,out/'last-dev-predictions.jsonl');improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
            emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            payload=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=step,exposures=exposures,best_dev_accuracy=best,config=config,
                difficulty_scores=scores,quality_history=quality_history,score_history=score_history,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            if a.smoke_steps and epoch==1:torch.save(payload,out/'diagnostic-epoch1.pth')
    assert digest(model)!=initial
    if not a.smoke_steps:
        assert step==3900 and exposures==495660
        assert all(int((np.stack(quality_history)==k).sum())==165220 for k in range(3))
    save(out/'completed.json',dict(method=code,seed=a.seed,epochs=epoch,global_step=step,exposures=exposures,supervised_views=2*exposures,smoke=bool(a.smoke_steps),
        teacher_unchanged=None,student_updated=True,last=metric,training_parameters=sum(p.numel() for p in parameters),inference_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('decoder.gtc_decoder.'))))

if __name__=='__main__':main()
