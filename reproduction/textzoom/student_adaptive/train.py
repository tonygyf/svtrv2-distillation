"""Independent candidate; frozen aligned comparison entry is not modified."""
import argparse,hashlib,json,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.train import digest,sequence_kd
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.data import normalize
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.transfer_control import kd_schedule,blend_gradients,install_gradient
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs,GeometryBatchSampler,collate,flat_grad
from reproduction.textzoom.student_adaptive.controller import StudentAdaptiveController

POLICIES=['student']
def code_for(policy,teacher,projection=False):return 'Aligned-Student' + ('' if teacher=='tiny' else '-BaseT') + ('-Proj' if projection else '')

@torch.inference_mode()
def evaluate(model,decoder,loader,path):
    model.eval();rows=[];errors=chars=correct=0
    for groups in loader:
        for g in groups:
            preds=decode_logits(model(g['lr'].cuda()),decoder.character)
            for key,pred,gt in zip(g['id'],preds,g['word']):
                p,t=normalize(pred),normalize(gt);n=Levenshtein.distance(p,t);errors+=n;chars+=len(t);correct+=p==t
                rows.append(dict(sample_id=key,prediction=pred,ground_truth=gt,correct=p==t,edits=n,view='lr'))
    assert len(rows)==837 and len({r['sample_id'] for r in rows})==837
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    return dict(accuracy=correct/837,cer=errors/chars,samples=837,character_errors=errors,characters=chars)

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',choices=POLICIES,required=True);p.add_argument('--teacher',choices=['tiny','base'],default='tiny');p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);p.add_argument('--active-smoke',action='store_true');p.add_argument('--projection',action='store_true');a=p.parse_args()
    if a.active_smoke and not a.smoke_steps:raise ValueError('Diagnostic phase override requires smoke')
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,objective,decoder,cfg=official_components();model=model.cuda();parameters=tuple(model.parameters());initial=digest(model)
    shared_mask=torch.cat([torch.full((v.numel(),),0. if n.startswith('decoder.gtc_decoder.') else 1.,device='cuda') for n,v in model.named_parameters()])
    teacher=None;thash=None;cache={};cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
    if a.policy!='supervised':
        teacher,_,_=ctc_model(a.teacher,ROOT/f'weights/{a.teacher}/best.pth');teacher=teacher.cuda().eval().requires_grad_(False);thash=digest(teacher)
        teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
        torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
    controller=StudentAdaptiveController();data=OfficialPairs('train',seed=a.seed);sampler=GeometryBatchSampler(data.items,a.seed)
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    batches=len(sampler);opt,scheduler=optimizer_for(model,cfg,30,batches);code=code_for(a.policy,a.teacher,a.projection)
    config=vars(a)|dict(method=code,epochs=30,batch_size=128,train_samples=16522,dev_samples=837,student_initial_sha256=initial,teacher_initial_sha256=thash,
        official_loss=cfg['Loss'],official_optimizer=cfg['Optimizer'],official_scheduler=cfg['LRScheduler'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        geometry='official MSR, no minimum width override, padding=False; ratio from native LR before augmentation',
        augmentation='official PARSeqAugPIL on student LR; HR teacher unaugmented; deterministic per sample/epoch',
        inference='official Tiny encoder+RCTC only; SGM used during training only',
        adaptation='TextZoom paired adapter, fixed logical batch128 with shape microbatches,30epochs; rejected augmentation falls back to same native image',
        KD='historical E3-B confidence-weighted K4 MC transcript CE, length-normalized, no frame KL; distinct from official supervised CTC',
        controller='training-only EMA of teacher-only vs student-only correct; one-step lag; factor .5..1 times progressive KD; shared-gradient cap and optional projection',
        infeasible_policy='official zero_infinity=True; count and identify every infeasible supervised target, never silently drop images',
        selection='fixedLast primary; earliest strict maximum dev word accuracy Best auxiliary; no test inference',
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sorted(list((ROOT/'reproduction/textzoom/aligned').glob('*.py'))+list((ROOT/'reproduction/textzoom/student_adaptive').glob('*.py')))},
        data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'))
    if (out/'config.json').exists():assert read(out/'config.json')==config,'Source/config mismatch'
    else:save(out/'config.json',config)
    if (out/'completed.json').exists():return
    start=1;step=exposures=0;best=-1.;warmup_hash=None
    if (out/'last.pth').exists():
        s=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(s['state_dict']);opt.load_state_dict(s['optimizer']);scheduler.load_state_dict(s['scheduler'])
        start=s['epoch']+1;step=s['global_step'];exposures=s['exposures'];best=s['best_dev_accuracy'];warmup_hash=s['warmup_hash'];controller.load_state_dict(s['student_controller'])
        torch.set_rng_state(s['rng_torch']);torch.cuda.set_rng_state_all(s['rng_cuda']);random.setstate(s['rng_python']);np.random.set_state(s['rng_numpy']);del s
        path=out/'events.jsonl';path.write_text(''.join(x+'\n' for x in path.read_text().splitlines() if json.loads(x)['epoch']<start))
    with (out/'events.jsonl').open('a',buffering=1) as stream:
        def emit(x):stream.write(json.dumps(x,allow_nan=False)+'\n');print(json.dumps(x,allow_nan=False),flush=True)
        for epoch in range(start,31):
            data.epoch=epoch;sampler.seed=a.seed+epoch;loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(a.seed+epoch))
            rng=torch.Generator(device='cuda').manual_seed(a.seed+epoch);model.train();begin=time.monotonic();seen=0;invalid=[];fallback=0;order=hashlib.sha256();input_hash=hashlib.sha256();totals={k:0. for k in ['ctc_loss','sgm_loss','supervised_loss','kd_loss','kd_coefficient','effective_kd_scale','student_factor','teacher_only_fraction','student_only_fraction']}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);token_count=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                opt.zero_grad(set_to_none=True);prepared=[];denominator=0.
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());input_hash.update(g['lr'].numpy().tobytes());fallback+=g['augmentation_fallback']
                    raw=w=teacher_correct=None
                    if teacher is not None:
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(g['hr'].cuda())
                        raw=cache.pop('logits');w,teacher_correct=reliability(raw,g['word'],decoder.character,'confidence');denominator+=float(w.sum())
                    prepared.append((g,raw,w,teacher_correct))
                scheduled,_=kd_schedule('adaptive',step+(15*batches if a.active_smoke else 0),batches)
                factor=controller.factor();coefficient=scheduled*factor
                controlled=coefficient>0;teacher_only=student_only=0
                gc=gk=None;metrics={};batch_values={k:0. for k in ['ctc_loss','sgm_loss','supervised_loss','kd_loss']}
                for g,raw,w,teacher_correct in prepared:
                    x=g['lr'].cuda();labels=[v.cuda() for v in g['labels']]
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        prediction=model(x,data=labels);losses=objective(prediction,[x]+labels)
                    logits=prediction['ctc_pred'];lengths=labels[-1];target=labels[-2]
                    student_correct=torch.tensor([normalize(p)==normalize(t) for p,t in zip(decode_logits(logits.detach(),decoder.character),g['word'])],device='cuda')
                    teacher_correct=teacher_correct.bool();teacher_only+=int((teacher_correct & ~student_correct).sum());student_only+=int((~teacher_correct & student_correct).sum())
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device='cuda')[None,:]<lengths[:,None]-1)).sum(1)
                    invalid.extend(key for key,bad in zip(g['id'],((lengths+repeats)>logits.shape[1]).tolist()) if bad)
                    fraction=len(x)/n;token_fraction=int((labels[3]+labels[6]).sum())/token_count
                    # Official CTC reduces per image; official SGM reduces over non-PAD substring targets.
                    sup=cfg['Loss']['ctc_weight']*losses['ctc_loss']*fraction+losses['gtc_loss']*token_fraction
                    kd=(sequence_kd(logits,raw,4,rng,reduction='none')*w).sum()/max(denominator,1e-12) if raw is not None else sup.new_zeros(())
                    if not torch.isfinite(sup+kd):raise FloatingPointError('Nonfinite aligned loss')
                    if controlled:
                        gs=flat_grad(sup,parameters,retain_graph=True);gt=flat_grad(kd,parameters)
                        gc=gs if gc is None else gc+gs;gk=gt if gk is None else gk+gt
                    else:(sup+coefficient*kd if coefficient else sup).backward()
                    for k,v in [('ctc_loss',losses['ctc_loss']*fraction),('sgm_loss',losses['gtc_loss']*token_fraction),('supervised_loss',sup),('kd_loss',kd)]:batch_values[k]+=float(v.detach())
                if controlled:
                    shared_gc=gc*shared_mask
                    if a.projection:
                        shared_update,metrics=blend_gradients(shared_gc,gk,coefficient,True,1.)
                        update=gc*(1-shared_mask)+shared_update
                    else:
                        scale=min(1.,float(shared_gc.norm()/gk.norm().clamp_min(1e-20)));update=gc+coefficient*scale*gk
                        metrics=dict(effective_kd_scale=coefficient*scale,ctc_grad_norm=float(shared_gc.norm()),kd_grad_norm=float(gk.norm()))
                    metrics['supervised_shared_grad_norm']=metrics.pop('ctc_grad_norm')
                    install_gradient(parameters,update);del gc,gk,update,shared_gc
                norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True);opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                controller.observe(teacher_only,student_only,n)
                batch_values.update(kd_coefficient=coefficient,effective_kd_scale=metrics.get('effective_kd_scale',coefficient),student_factor=factor,teacher_only_fraction=teacher_only/n,student_only_fraction=student_only/n)
                for k,v in batch_values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,grad_norm=float(norm),lr=opt.param_groups[0]['lr'],**batch_values,**{k:v for k,v in metrics.items() if k not in batch_values}))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,augmentation_fallback=fallback,infeasible_samples=len(invalid),infeasible_ids=invalid,sample_order_sha256=order.hexdigest(),augmented_input_sha256=input_hash.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            metric=evaluate(model,decoder,dev,out/'last-dev-predictions.jsonl');improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
            emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if epoch==5:warmup_hash=digest(model)
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            payload=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=step,exposures=exposures,best_dev_accuracy=best,warmup_hash=warmup_hash,student_controller=controller.state_dict(),config=config,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            if a.smoke_steps:break
    if teacher is not None:assert digest(teacher)==thash and all(p.grad is None for p in teacher.parameters())
    assert digest(model)!=initial
    if not a.smoke_steps:assert step==3900 and exposures==495660
    save(out/'completed.json',dict(method=code,seed=a.seed,teacher=a.teacher,epochs=epoch,global_step=step,exposures=exposures,smoke=bool(a.smoke_steps),teacher_unchanged=True if teacher is not None else None,student_updated=True,warmup_hash=warmup_hash,student_controller=controller.state_dict(),last=metric,training_parameters=sum(p.numel() for p in parameters),inference_parameters=sum(p.numel() for n,p in model.named_parameters() if not n.startswith('decoder.gtc_decoder.'))))
if __name__=='__main__':main()
