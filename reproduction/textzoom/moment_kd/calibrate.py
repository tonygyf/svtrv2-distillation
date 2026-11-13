"""One train-only, fixed initialization RMS-gradient calibration; no optimizer."""
import hashlib
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,GeometryBatchSampler,collate,flat_grad
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.train import digest
from reproduction.textzoom.moment_kd.loss import sequence_terms,moment_terms,gradient_metrics

OUT=ROOT/'reproduction/results/textzoom/moment-kd'
SEED=20261113


def main():
    assert (OUT/'protocol.json').exists(),'Register the intervention before calibration'
    if (OUT/'calibration.json').exists():return
    torch.set_num_threads(2);seed_everything(SEED)
    model,objective,decoder,cfg=official_components();model=model.cuda().train();initial=digest(model)
    parameters=tuple(v for n,v in model.named_parameters() if not n.startswith('decoder.gtc_decoder.'))
    buffers=[(v,v.detach().clone()) for v in model.buffers()]
    cpu,cuda=torch.get_rng_state(),torch.cuda.get_rng_state_all()
    teacher,_,td=ctc_model('base',ROOT/'weights/base/best.pth');assert td.character==decoder.character
    teacher=teacher.cuda().eval().requires_grad_(False);teacher_hash=digest(teacher);cache={}
    teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(raw=o.detach()))
    torch.set_rng_state(cpu);torch.cuda.set_rng_state_all(cuda)
    data=OfficialPairs('train',seed=SEED);sampler=GeometryBatchSampler(data.items,SEED+1)
    loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(SEED+1))
    rng=torch.Generator(device='cuda').manual_seed(SEED+1)
    rows=[];identifiers=[]
    for bi,groups in enumerate(loader):
        n=sum(len(g['id']) for g in groups)
        if n!=128:continue
        tokens=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
        prepared=[];denominator=0.
        for g in groups:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(g['hr'].cuda())
            raw=cache.pop('raw');w,_=reliability(raw,g['word'],decoder.character,'confidence')
            denominator+=float(w.sum());prepared.append((g,raw,w));identifiers.extend(g['id'])
        grads=[None]*4;old_value=raw_value=ctc_value=supervised_value=0.
        for g,teacher_raw,w in prepared:
            x=g['lr'].cuda();labels=[v.cuda() for v in g['labels']]
            prediction,sup,ctc,_=supervised_loss(model,objective,cfg,x,labels,n,tokens)
            old,_,stats=sequence_terms(prediction['ctc_pred'],teacher_raw,4,rng)
            raw,student_length,teacher_length=moment_terms(prediction['ctc_pred'],teacher_raw)
            old=(old*w).sum()/max(denominator,1e-12);raw=(raw*w).sum()/max(denominator,1e-12)
            _,aux,_,_=supervised_loss(model,objective,cfg,x,labels,n,tokens)
            actual_ctc=.5*cfg['Loss']['ctc_weight']*ctc
            losses=[actual_ctc,.5*(sup+aux),old,raw]
            for i,loss in enumerate(losses):
                value=flat_grad(loss,parameters,retain_graph=i<3)
                grads[i]=value if grads[i] is None else grads[i]+value
            old_value+=float(old.detach());raw_value+=float(raw.detach());ctc_value+=float(actual_ctc.detach());supervised_value+=float((.5*(sup+aux)).detach())
        row=dict(batch=bi+1,samples=n,old_kd_loss=old_value,moment_loss=raw_value,ctc_loss=ctc_value,supervised_loss=supervised_value,
                 **gradient_metrics(*grads,beta=1.,gamma=1.,coefficient=1.))
        rows.append(row)
        with torch.no_grad():
            for value,original in buffers:value.copy_(original)
        assert all(p.grad is None for p in model.parameters())
        if len(rows)==8:break
    assert len(rows)==8 and len(identifiers)==len(set(identifiers))==1024
    old_sq=sum(r['historical_kd_grad_norm']**2 for r in rows)
    moment_sq=sum(r['moment_grad_norm']**2 for r in rows)
    gamma=(old_sq/moment_sq)**.5
    combined_sq=sum(r['historical_kd_grad_norm']**2+gamma**2*r['moment_grad_norm']**2+2*gamma*r['historical_moment_dot'] for r in rows)
    beta=(old_sq/combined_sq)**.5
    assert all(0<v<1e6 and torch.isfinite(torch.tensor(v)) for v in [beta,gamma])
    assert digest(model)==initial and digest(teacher)==teacher_hash
    audit=read(ROOT/'reproduction/results/textzoom/data-audit.json')
    dev={f"{s}/{r['index']:09d}" for s,items in audit['splits'].items() for r in items if r.get('partition')=='dev'}
    assert not dev.intersection(identifiers)
    save(OUT/'calibration.json',dict(status='complete',beta=beta,gamma=gamma,seed=SEED,batches=8,samples=1024,
        rule='gamma=RMS(old)/RMS(moment); beta=RMS(old)/RMS(old+gamma*moment); shared encoder+CTC; fixed constants for all seeds/steps',
        sample_ids=identifiers,sample_ids_sha256=hashlib.sha256(('\n'.join(identifiers)).encode()).hexdigest(),
        model_initial_sha256=initial,teacher_sha256=teacher_hash,rows=rows,
        no_optimizer_updates=True,train_only=True,dev_overlap=0,
        initial_component_rms_ratio=gamma*(moment_sq/old_sq)**.5,
        initial_gradient_rms_ratio_after_scaling=beta*(combined_sq/old_sq)**.5,
        limits='Matches initialization gradient RMS only; later gradient magnitude and direction may diverge. No Dev or test scores used.'))
    print('CALIBRATED',dict(beta=beta,gamma=gamma),flush=True)


if __name__=='__main__':main()
