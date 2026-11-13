"""Shared-parameter HR/LR training branches; deployment is unchanged official Tiny."""
import argparse,hashlib,json,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.train import digest,sequence_kd
from reproduction.textzoom.drop_path.consistency_loss import symmetric_kl
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.transfer_control import kd_schedule
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.geometry.model import synthetic_lr


def code_for(auxiliary,augment,kd):
    suffix=('A' if augment else '')+{'none':'','lr':'L','hr':'H'}[auxiliary]+('K' if kd else '')
    return 'Consistency-DualLR'


def supervised_loss(model,objective,cfg,x,labels,n,token_count):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        prediction=model(x,data=labels);losses=objective(prediction,[x]+labels)
    fraction=len(x)/n;tokens=int((labels[3]+labels[6]).sum())/token_count
    sup=cfg['Loss']['ctc_weight']*losses['ctc_loss']*fraction+losses['gtc_loss']*tokens
    return prediction,sup,losses['ctc_loss']*fraction,losses['gtc_loss']*tokens


def main():
    p=argparse.ArgumentParser();p.add_argument('--auxiliary',choices=['none','lr','hr'],default='none')
    p.add_argument('--augment',action='store_true');p.add_argument('--kd',action='store_true')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--calibration-file',default='reproduction/results/textzoom/drop-path-factorial/consistency-calibration.json')
    a=p.parse_args();assert a.auxiliary=='lr' and not a.augment and not a.kd
    kl_weight=read(ROOT/a.calibration_file)['weight']
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,objective,decoder,cfg=official_components();model=model.cuda();initial=digest(model);parameters=tuple(model.parameters())
    teacher=None;thash=None;cache={};cpu=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all()
    if a.kd:
        teacher,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth');teacher=teacher.cuda().eval().requires_grad_(False);thash=digest(teacher)
        teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
        torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
    data=OfficialPairs('train',seed=a.seed);sampler=GeometryBatchSampler(data.items,a.seed)
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    batches=len(sampler);assert batches==130
    opt,scheduler=optimizer_for(model,cfg,30,batches);code=code_for(a.auxiliary,a.augment,a.kd)
    files=[ROOT/'reproduction/textzoom/drop_path/consistency_train.py',ROOT/'reproduction/textzoom/drop_path/consistency_calibrate.py',ROOT/'reproduction/textzoom/drop_path/consistency_loss.py']+list((ROOT/'reproduction/textzoom/domain_transfer').glob('*.py'))+[ROOT/'reproduction/textzoom/geometry/model.py']+list((ROOT/'reproduction/textzoom/aligned').glob('*.py'))
    config=vars(a)|dict(method=code,consistency_weight=kl_weight,calibration_sha256=sha(ROOT/a.calibration_file),consistency='two training-mode forwards of the exact same LR tensor; symmetric per-frame KL averaged over frames and logical batch; no teacher, no masking of blank; standard 0.5/0.5 CTC+SGM supervision',epochs=30,batch_size=128,train_samples=16522,dev_samples=837,student_initial_sha256=initial,teacher_initial_sha256=thash,
        official_loss=cfg['Loss'],official_optimizer=cfg['Optimizer'],official_scheduler=cfg['LRScheduler'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        geometry='official MSR from native LR ratio; no minimum-width override',inference='unmodified official Tiny encoder+RCTC, LR only; no extra parameters',
        augmentation='official PARSeq LR; A replaces 30% with resized paired-HR blur/downsample/noise, no PARSeq on replacements; private RNG',
        branch='single shared recognizer; auxiliary HR or duplicate LR; average two official supervised losses; only main LR branch distilled',
        budget='3900 optimizer steps; auxiliary doubles supervised views, LR duplicate controls extra forwards/labels; no claim equal FLOPs to single-view',
        KD='no HR teacher; symmetric same-LR stochastic-frame KL only; original CTC plus SGM supervision remains unchanged',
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
            rng=torch.Generator(device='cuda').manual_seed(a.seed+epoch);aug_rng=torch.Generator(device='cuda').manual_seed(a.seed+10000+epoch)
            model.train();begin=time.monotonic();seen=synthetic_count=0;order=hashlib.sha256();input_hash=hashlib.sha256();invalid=[];fallback=0
            totals={k:0. for k in ['ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','kd_loss','kd_coefficient','consistency_loss']}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);token_count=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                opt.zero_grad(set_to_none=True);prepared=[];denominator=0.
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());fallback+=g['augmentation_fallback']
                    x=g['lr'].cuda();hr=g['hr'].cuda();raw=w=None
                    if a.augment:
                        mask=torch.rand(len(x),device='cuda',generator=aug_rng)<.3
                        if mask.any():x=x.clone();x[mask]=synthetic_lr(hr[mask],aug_rng)
                        synthetic_count+=int(mask.sum())
                    input_hash.update(x.detach().cpu().numpy().tobytes())
                    if teacher is not None:
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(hr)
                        raw=cache.pop('logits');w,_=reliability(raw,g['word'],decoder.character,'confidence');denominator+=float(w.sum())
                    prepared.append((g,x,hr,raw,w))
                coefficient,_=kd_schedule('e3b' if a.kd else 'supervised',step,batches)
                values={k:0. for k in totals};share=.5 if a.auxiliary!='none' else 1.
                for g,x,hr,raw,w in prepared:
                    labels=[v.cuda() for v in g['labels']]
                    pred,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,token_count)
                    logits=pred['ctc_pred'];target=labels[-2];lengths=labels[-1]
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device='cuda')[None,:]<lengths[:,None]-1)).sum(1)
                    invalid.extend(key for key,bad in zip(g['id'],((lengths+repeats)>logits.shape[1]).tolist()) if bad)
                    pred2,aux,_,_=supervised_loss(model,objective,cfg,x,labels,n,token_count)
                    kl=symmetric_kl(logits,pred2['ctc_pred']).sum()/n
                    loss=share*(sup+aux)+kl_weight*kl
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite supervised/consistency loss')
                    if step<3:
                        gradients=torch.autograd.grad(kl,tuple(model.encoder.parameters()),retain_graph=True,allow_unused=True)
                        norm_kl=sum(float(v.detach().float().square().sum()) for v in gradients if v is not None)**.5
                        assert norm_kl>0 and np.isfinite(norm_kl)
                        emit(dict(event='consistency_gradient_check',step=step+1,encoder_grad_norm=norm_kl,frames=logits.shape[1]))
                    loss.backward()
                    values['ctc_loss']+=float(ctc.detach());values['sgm_loss']+=float(sgm.detach())
                    values['supervised_loss']+=float(sup.detach());values['auxiliary_supervised_loss']+=float(aux.detach())
                    values['consistency_loss']+=float(kl.detach())
                norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True);opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                values['kd_coefficient']=coefficient
                for k,v in values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,grad_norm=float(norm),lr=opt.param_groups[0]['lr'],**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,supervised_views=seen*(2 if a.auxiliary!='none' else 1),synthetic_samples=synthetic_count,augmentation_fallback=fallback,infeasible_ids=invalid,sample_order_sha256=order.hexdigest(),augmented_input_sha256=input_hash.hexdigest(),**{k:v/seen for k,v in totals.items()}))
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
    save(out/'completed.json',dict(method=code,seed=a.seed,epochs=epoch,global_step=step,exposures=exposures,supervised_views=exposures*(2 if a.auxiliary!='none' else 1),smoke=bool(a.smoke_steps),teacher_unchanged=True if teacher is not None else None,student_updated=True,last=metric,training_parameters=sum(p.numel() for p in parameters),inference_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('decoder.gtc_decoder.'))))
if __name__=='__main__':main()
