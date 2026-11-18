"""Fixed-protocol frequency/glyph branch screens; no author-model reproduction claim."""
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
from reproduction.common import ROOT, seed_everything
from reproduction.textzoom.aligned.components import official_components, optimizer_for, OfficialPairs, GeometryBatchSampler, collate
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.e3_pilot import save, read, sha
from reproduction.textzoom.train import digest
from .model import BranchRecognizer as NeckRecognizer
from .glyph import glyph_loss, FONT_HASH

OUT = ROOT/'reproduction/results/textzoom/visual-branches'
RUNS = ROOT/'reproduction/runs/textzoom-visual-branches-20261117'


def source_hashes():
    files = set((ROOT/'reproduction/textzoom/visual_neck').glob('*.py'))
    files.update((ROOT/'reproduction/textzoom/aligned').glob('*.py'))
    files.update([ROOT/'reproduction/textzoom/domain_transfer/train.py', ROOT/'reproduction/textzoom/data.py',
                  ROOT/'reproduction/textzoom/geometry/data.py', ROOT/'reproduction/common.py', ROOT/'weights/tiny/config.yml'])
    for part in ('modeling', 'losses', 'optimizer', 'preprocess', 'postprocess'):
        files.update((ROOT/'openrec'/part).rglob('*.py'))
    files.add(ROOT/'tools/data/ratio_dataset_tvresize.py')
    files.update((ROOT/'reproduction/textzoom/visual_branches').glob('*.py'))
    return {str(f.relative_to(ROOT)): sha(f) for f in sorted(files)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['freq','fusion','glyph','glyph_aux'],required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',required=True)
    p.add_argument('--smoke-steps',type=int,default=0)
    a=p.parse_args();seed_everything(a.seed)
    out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    if not a.smoke_steps:
        protocol=read(OUT/'protocol.json')
        assert protocol['source_sha256']==source_hashes(), 'Frozen source changed'
    base,objective,decoder,cfg=official_components();initial_base=digest(base)
    model=NeckRecognizer(base,a.method,a.seed).cuda();initial=digest(model)
    parameters=tuple(model.parameters());data=OfficialPairs('train',seed=a.seed)
    sampler=GeometryBatchSampler(data.items,a.seed)
    assert len(data)==16522 and len(sampler)==130
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    opt,scheduler=optimizer_for(model,cfg,30,len(sampler))
    config=vars(a)|dict(method='Branch-'+a.method,epochs=30,steps=3900,train_samples=16522,dev_samples=837,
        initialization_base_sha256=initial_base,initialization_sha256=initial,pretrained_sha256=sha(ROOT/'weights/tiny/best.pth'),
        source_sha256=source_hashes(),commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'),
        optimizer=cfg['Optimizer'],scheduler=cfg['LRScheduler'],effective_peak_lr=cfg['Optimizer']['lr']*128/1024,
        objective=cfg['Loss'],training='single LR, official MSR/PARSeq/SGM; no HR/KD/curriculum; one recognition forward per microbatch',
        neck='Independent paper-inspired adaptation; spatial size preserved; zero output projection for fused branches',
        glyph_coefficient=1.0 if a.method.startswith('glyph') else 0.,canonical_font_sha256=FONT_HASH,
        provenance='FreqFusion/CAM principles independently implemented; not original author architectures or pretrained weights',
        selection='fixed Last primary; Best chosen by Dev word accuracy; exposed Dev exploratory only; no Test/ESTR',
        train_parameters=sum(v.numel() for v in parameters),neck_parameters=sum(v.numel() for v in model.neck.parameters()),
        inference_parameters=sum(v.numel() for k,v in model.named_parameters() if not k.startswith('base.decoder.gtc_decoder.') and not (a.method=='glyph_aux' and k.startswith('neck.')) and not (a.method=='glyph' and k.startswith('neck.classifier.'))))
    if (out/'config.json').exists():assert read(out/'config.json')==config,'Do not overwrite mismatched run'
    else:save(out/'config.json',config)
    if (out/'completed.json').exists():return
    assert not (out/'last.pth').exists(),'Use a new directory; automatic resume is intentionally disabled'
    step=exposures=0;best=-1.;all_begin=time.monotonic()
    with (out/'events.jsonl').open('x',buffering=1) as stream:
        def emit(row):
            stream.write(json.dumps(row,allow_nan=False)+'\n');print(json.dumps(row,allow_nan=False),flush=True)
        for epoch in range(1,31):
            data.epoch=epoch;sampler.seed=a.seed+epoch
            loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(a.seed+epoch))
            model.train();begin=time.monotonic();seen=0;invalid=[];fallback=0
            order=hashlib.sha256();inputs=hashlib.sha256();totals={k:0. for k in ('supervised_loss','ctc_loss','sgm_loss','auxiliary_loss')}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups)
                tokens=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                opt.zero_grad(set_to_none=True);values={k:0. for k in totals}
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());inputs.update(g['lr'].numpy().tobytes());fallback+=g['augmentation_fallback']
                    x=g['lr'].cuda();labels=[v.cuda() for v in g['labels']]
                    pred,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,tokens)
                    auxiliary=sup.new_zeros(())
                    if a.method.startswith('glyph'):
                        glyph_logits=model.neck.glyph_logits;model.neck.glyph_logits=None
                        auxiliary=glyph_loss(glyph_logits,g['word'],decoder.character).sum()/n
                    if not torch.isfinite(sup+auxiliary):raise FloatingPointError('Nonfinite supervision')
                    length=labels[-1];target=labels[-2];t=pred['ctc_pred'].shape[1]
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device=x.device)[None]<length[:,None]-1)).sum(1)
                    invalid.extend(key for key,bad in zip(g['id'],((length+repeats)>t).tolist()) if bad)
                    (sup+auxiliary).backward()
                    for key,val in [('supervised_loss',sup),('ctc_loss',ctc),('sgm_loss',sgm),('auxiliary_loss',auxiliary)]:values[key]+=float(val.detach())
                norm=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True)
                assert norm>0
                neck_grad=sum(float(v.grad.detach().float().square().sum()) for v in model.neck.parameters() if v.grad is not None)**.5
                opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                for key,val in values.items():totals[key]+=val*n
                if step%10==0 or a.smoke_steps:
                    emit(dict(event='train',epoch=epoch,step=step,lr=opt.param_groups[0]['lr'],grad_norm=float(norm),neck_grad_norm=neck_grad,**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,augmentation_fallback=fallback,infeasible_ids=invalid,
                sample_order_sha256=order.hexdigest(),augmented_input_sha256=inputs.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            metric=evaluate(model,decoder,dev,out/'last-dev-predictions.jsonl')
            improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
            emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            payload=dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,
                global_step=step,exposures=exposures,best_dev_accuracy=best,config=config,rng_torch=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            save(out/'progress.json',dict(epoch=epoch,step=step,metrics=metric,elapsed_seconds=time.monotonic()-all_begin,remaining_seconds=(30-epoch)*(time.monotonic()-all_begin)/epoch))
            if a.smoke_steps:break
    assert digest(model.base)!=initial_base,'Student did not update'
    assert config['source_sha256']==source_hashes(),'Source changed while training'
    if not a.smoke_steps:assert step==3900 and exposures==495660
    save(out/'completed.json',dict(method=config['method'],seed=a.seed,epochs=epoch,global_step=step,exposures=exposures,
        last=metric,smoke=bool(a.smoke_steps),student_updated=True,train_parameters=config['train_parameters'],
        inference_parameters=config['inference_parameters'],neck_parameters=config['neck_parameters'],elapsed_seconds=time.monotonic()-all_begin))

if __name__=='__main__':main()
