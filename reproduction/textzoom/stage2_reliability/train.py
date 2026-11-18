"""Stage2: same coarse-edge target/head; change reliability weights only."""
import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from reproduction.common import ROOT, seed_everything
from reproduction.textzoom.aligned.components import official_components, optimizer_for, OfficialPairs, GeometryBatchSampler
from reproduction.textzoom.aligned.train import evaluate
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.textzoom.e3_pilot import save, read, sha
from reproduction.textzoom.train import digest
from reproduction.textzoom.structure_aux.targets import CACHE
from reproduction.textzoom.structure_aux.data import StructurePairs, structure_collate
from reproduction.textzoom.structure_aux.head import StructureHead, edge_loss
from reproduction.textzoom.structure_aux.ctc import dctc_aux
from .policy import Reliability

RESULTS = ROOT/'reproduction/results/textzoom/stage2-reliability'
ORIGINAL = ROOT/'reproduction/results/textzoom/structure-aux'
METHODS = ('fixed', 'adaptive')


def tracked_files():
    files=set((ROOT/'reproduction/textzoom/structure_aux').glob('*.py'))
    files.update((ROOT/'reproduction/textzoom/stage2_reliability').glob('*.py'))
    files.update((ROOT/'reproduction/textzoom/aligned').glob('*.py'))
    files.update([ROOT/'reproduction/textzoom/domain_transfer/train.py',ROOT/'reproduction/textzoom/data.py',ROOT/'reproduction/textzoom/geometry/data.py',ROOT/'reproduction/common.py'])
    for sub in ('modeling','losses','optimizer','preprocess'):
        files.update((ROOT/'openrec'/sub).rglob('*.py'))
    files.update([ROOT/'tools/data/ratio_dataset_tvresize.py',ROOT/'weights/tiny/config.yml'])
    return files

def source_hashes():return {str(f.relative_to(ROOT)):sha(f) for f in sorted(tracked_files())}


def make_head(seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed+10000)
        head = StructureHead().cuda()
    return head


def norm(grads):
    return sum(float(g.detach().float().square().sum()) for g in grads if g is not None)**.5


def calibration():
    """One fixed train-only batch, initialization, RNG and BN restored by fresh process."""
    seed_everything(42)
    model, objective, _, cfg = official_components(); model.cuda().train(); head = make_head(42)
    cache = {}; handle = model.encoder.register_forward_hook(lambda m,i,o:cache.update(feature=o))
    data = StructurePairs('train', CACHE, seed=42); sampler = GeometryBatchSampler(data.items, 43)
    loader = DataLoader(data, batch_sampler=sampler, num_workers=4, collate_fn=structure_collate,
                        generator=torch.Generator().manual_seed(43))
    groups = next(iter(loader)); n = sum(len(g['id']) for g in groups)
    tokens = sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
    valid_count = sum(int((g['edge_valid'].flatten(1).sum(1)>0).sum()) for g in groups)
    parameters = tuple(model.encoder.parameters()); sup_grads = [torch.zeros_like(p) for p in parameters]
    edge_grads = [torch.zeros_like(p) for p in parameters]; ids = []
    for g in groups:
        x = g['lr'].cuda(); labels = [v.cuda() for v in g['labels']]
        _, sup, _, _ = supervised_loss(model, objective, cfg, x, labels, n, tokens)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            per, keep = edge_loss(head(cache.pop('feature')), g['edge'].cuda(), g['edge_valid'].cuda())
        aux = per.sum()/max(valid_count, 1)
        gs = torch.autograd.grad(sup, parameters, retain_graph=True, allow_unused=True)
        ga = torch.autograd.grad(aux, parameters, allow_unused=True)
        for a,b in zip(sup_grads, gs):
            if b is not None:a.add_(b.detach())
        for a,b in zip(edge_grads, ga):
            if b is not None:a.add_(b.detach())
        ids.extend(g['id'])
    sn, an = norm(sup_grads), norm(edge_grads)
    assert sn > 0 and an > 0 and np.isfinite([sn, an]).all()
    result = dict(lambda_edge=.1*sn/an, supervised_encoder_norm=sn, raw_edge_encoder_norm=an,
        target_ratio=.1, sample_ids=ids, valid_samples=valid_count, training_only=True,
        target_manifest_sha256=sha(CACHE/'manifest.json'), calibration_source_sha256=sha(Path(__file__)))
    save(RESULTS/'calibration.json', result); handle.remove(); print(json.dumps(result), flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS,default='fixed')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--output');p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--calibrate',action='store_true');p.add_argument('--zero-edge-smoke',action='store_true')
    a=p.parse_args()
    if a.calibrate:calibration();return
    assert a.output and (not a.zero_edge_smoke or a.smoke_steps)
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    manifest=read(CACHE/'manifest.json');assert manifest['gate_passed']
    model,objective,decoder,cfg=official_components();model.cuda();initial=digest(model)
    head=make_head(a.seed) if a.method in METHODS else None
    encoder_cache={};handle=model.encoder.register_forward_hook(lambda m,i,o:encoder_cache.update(feature=o))
    # Same grouping/order for original parameters. Auxiliary parameters append only.
    optimization_model=nn.ModuleDict({'recognizer':model,**({'structure_head':head} if head is not None else {})})
    parameters=tuple(optimization_model.parameters())
    data=StructurePairs('train',CACHE,seed=a.seed);sampler=GeometryBatchSampler(data.items,a.seed)
    from reproduction.textzoom.aligned.components import collate
    dev=DataLoader(OfficialPairs('dev',seed=a.seed),batch_size=128,num_workers=4,collate_fn=collate,generator=torch.Generator().manual_seed(0))
    assert len(data)==16522 and len(sampler)==130
    opt,scheduler=optimizer_for(optimization_model,cfg,30,len(sampler))
    weight=(0. if a.zero_edge_smoke else read(ORIGINAL/'calibration.json')['lambda_edge']) if head is not None else 0.
    code='Stage2-'+a.method
    policy=Reliability([json.loads(r) for r in (CACHE/'rows.jsonl').read_text().splitlines()],a.method)
    files=tracked_files()
    if not a.smoke_steps:assert read(RESULTS/'protocol.json')['source_sha256']=={str(f.relative_to(ROOT)):sha(f) for f in sorted(files)}, 'Frozen source changed'
    cfg_run=vars(a)|dict(method=code,epochs=30,batch_size=128,train_samples=16522,dev_samples=837,
        initialization_sha256=initial,pretrained_checkpoint_sha256=sha(ROOT/'weights/tiny/best.pth'),
        source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sorted(files)},
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'),
        target_manifest_sha256=sha(CACHE/'manifest.json'),target_rows_sha256=sha(CACHE/'rows.jsonl'),lambda_edge=weight,
        reliability='fixed: clipped registration correlation; adaptive: prior times previous-epoch residual EMA inverse; bounded floor .25; sum(weights) normalization over logical batch',
        scope='sample-level reliability proxy, not calibrated pixelwise correctness; not a PRISM reproduction',
        dctc='official .1 CTC + SGM, add .1*.1*CE summed valid time steps per image' if a.method=='dctc' else None,
        effective_peak_lr=cfg['Optimizer']['lr']*128/1024,official_loss=cfg['Loss'],
        policy='one LR recognition forward; original MSR/PARSeq/SGM; fixed Last; no Test or ESTR; edge is coarse target, not glyph GT')
    if (out/'config.json').exists():assert read(out/'config.json')==cfg_run,'Source/config changed; do not overwrite run'
    else:save(out/'config.json',cfg_run)
    if (out/'completed.json').exists():return
    step=exposures=0;best=-1.;start=1
    if (out/'last.pth').exists():
        state=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(state['state_dict'],strict=True)
        if head is not None:head.load_state_dict(state['auxiliary_state_dict'])
        opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);start=state['epoch']+1
        step=state['global_step'];exposures=state['exposures'];best=state['best_dev_accuracy']
        policy.load_state_dict(state['reliability_state'])
        torch.set_rng_state(state['rng_torch']);torch.cuda.set_rng_state_all(state['rng_cuda']);random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy'])
        events=out/'events.jsonl';events.write_text(''.join(line+'\n' for line in events.read_text().splitlines() if json.loads(line)['epoch']<start));del state
    all_begin=time.monotonic()
    with (out/'events.jsonl').open('a',buffering=1) as stream:
        def emit(row):stream.write(json.dumps(row,allow_nan=False)+'\n');print(json.dumps(row,allow_nan=False),flush=True)
        for epoch in range(start,31):
            data.epoch=epoch;sampler.seed=a.seed+epoch
            loader=DataLoader(data,batch_sampler=sampler,num_workers=4,collate_fn=structure_collate,generator=torch.Generator().manual_seed(a.seed+epoch))
            model.train()
            if head is not None:head.train()
            begin=time.monotonic();seen=usable=0;invalid=[];order=hashlib.sha256();inputs=hashlib.sha256()
            totals={k:0. for k in ('supervised_loss','ctc_loss','sgm_loss','auxiliary_loss')}
            for bi,groups in enumerate(loader):
                n=sum(len(g['id']) for g in groups);tokens=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups)
                valid_count=sum(int((g['edge_valid'].flatten(1).sum(1)>0).sum()) for g in groups)
                for g in groups:g['reliability']=torch.tensor(policy.weights(g['id']),dtype=torch.float32)*(g['edge_valid'].flatten(1).sum(1)>0)
                total_reliability=sum(float(g['reliability'].sum()) for g in groups)
                opt.zero_grad(set_to_none=True);values={k:0. for k in totals}
                for g in groups:
                    order.update(('\n'.join(g['id'])+'\n').encode());inputs.update(g['lr'].numpy().tobytes())
                    x=g['lr'].cuda();labels=[v.cuda() for v in g['labels']]
                    pred,sup,ctc,sgm=supervised_loss(model,objective,cfg,x,labels,n,tokens)
                    feature=encoder_cache.pop('feature');aux=sup.new_zeros(())
                    if head is not None:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            per,keep=edge_loss(head(feature),g['edge'].cuda(),g['edge_valid'].cuda())
                        r=g['reliability'].cuda()*keep
                        aux=(per*r).sum()/max(total_reliability,1e-8);usable+=int(keep.sum());aux=weight*aux
                        policy.observe(g['id'],per.detach().float().cpu().tolist(),keep.cpu().tolist())
                    elif a.method=='dctc':aux=.01*dctc_aux(pred['ctc_pred'],labels[-2],labels[-1]).sum()/n
                    t=pred['ctc_pred'].shape[1];target=labels[-2];length=labels[-1]
                    repeats=((target[:,1:]==target[:,:-1])&(torch.arange(target.shape[1]-1,device='cuda')[None]<length[:,None]-1)).sum(1)
                    invalid.extend(key for key,bad in zip(g['id'],((length+repeats)>t).tolist()) if bad)
                    if step==0 and head is not None and weight:
                        gs=torch.autograd.grad(sup,tuple(model.encoder.parameters()),retain_graph=True,allow_unused=True)
                        ga=torch.autograd.grad(aux,tuple(model.encoder.parameters()),retain_graph=True,allow_unused=True)
                        sn,an=norm(gs),norm(ga);dot=sum(float((u.detach().float()*v.detach().float()).sum()) for u,v in zip(gs,ga) if u is not None and v is not None)
                        assert an>0 and np.isfinite(an)
                        emit(dict(event='gradient_diagnostic',epoch=epoch,step=step+1,supervised_norm=sn,auxiliary_norm=an,cosine=dot/max(sn*an,1e-20)))
                    loss=sup+aux
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                    for key,v in [('supervised_loss',sup),('ctc_loss',ctc),('sgm_loss',sgm),('auxiliary_loss',aux)]:values[key]+=float(v.detach())
                grad=torch.nn.utils.clip_grad_norm_(parameters,5,error_if_nonfinite=True)
                assert grad>0
                opt.step();scheduler.step();step+=1;seen+=n;exposures+=n
                for k,v in values.items():totals[k]+=v*n
                if step%10==0 or a.smoke_steps:emit(dict(event='train',epoch=epoch,step=step,lr=opt.param_groups[0]['lr'],grad_norm=float(grad),lambda_edge=weight,reliability_mean=total_reliability/max(valid_count,1),**values))
                if a.smoke_steps and bi+1>=a.smoke_steps:break
            emit(dict(event='transfer_epoch',epoch=epoch,step=step,samples=seen,valid_structure_samples=usable,infeasible_ids=invalid,
                sample_order_sha256=order.hexdigest(),augmented_input_sha256=inputs.hexdigest(),**{k:v/seen for k,v in totals.items()}))
            policy.finish_epoch()
            metric=evaluate(model,decoder,dev,out/'last-dev-predictions.jsonl');improved=metric['accuracy']>best;best=max(best,metric['accuracy'])
            emit(dict(event='validation',epoch=epoch,step=step,metrics=metric,epoch_seconds=time.monotonic()-begin))
            if improved:(out/'best-dev-predictions.jsonl').write_bytes((out/'last-dev-predictions.jsonl').read_bytes())
            payload=dict(reliability_state=policy.state_dict(),state_dict=model.state_dict(),auxiliary_state_dict=head.state_dict() if head is not None else None,
                optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,global_step=step,exposures=exposures,best_dev_accuracy=best,
                config=cfg_run,rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
            for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
                tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
            save(out/'progress.json',dict(epoch=epoch,step=step,metrics=metric,elapsed_seconds=time.monotonic()-all_begin,remaining_seconds=(30-epoch)*(time.monotonic()-all_begin)/(epoch-start+1)))
            if a.smoke_steps:break
    handle.remove();assert digest(model)!=initial
    assert cfg_run['source_sha256']=={str(f.relative_to(ROOT)):sha(f) for f in sorted(files)}, 'Source changed during training'
    if not a.smoke_steps:assert step==3900 and exposures==495660
    save(out/'completed.json',dict(method=code,seed=a.seed,epochs=epoch,global_step=step,exposures=exposures,smoke=bool(a.smoke_steps),last=metric,
        training_parameters=sum(p.numel() for p in parameters),inference_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('decoder.gtc_decoder.')),
        student_updated=True,teacher='no teacher',elapsed_seconds=time.monotonic()-all_begin))

if __name__=='__main__':main()
