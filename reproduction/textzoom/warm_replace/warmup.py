"""Fit only the cold FFN to the frozen official FFN on 1024 train LR images."""
import argparse,hashlib,json,time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from reproduction.common import ROOT,seed_everything
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,GeometryBatchSampler,collate
from reproduction.textzoom.functional_replace.model import NeckRecognizer
from reproduction.textzoom.e3_pilot import save,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['reset','convglu'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True)
    a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    assert not (out/'prewarm.pth').exists(), 'Refuse to overwrite initialization'
    seed_everything(a.seed);base,_,_,_=official_components();base=base.cuda().eval().requires_grad_(False)
    block=base.encoder.stages[0].blocks[0];cache={};records=[];ids=[]
    h0=block.register_forward_pre_hook(lambda m,args:cache.update(shape=tuple(args[0].shape[-2:])))
    h1=block.mlp.register_forward_hook(lambda m,args,y:cache.update(x=args[0].detach().cpu(),y=y.detach().cpu()))
    data=OfficialPairs('train',seed=a.seed,augment=False);data.epoch=1;sampler=GeometryBatchSampler(data.items,a.seed+1)
    loader=DataLoader(data,batch_sampler=sampler,num_workers=2,collate_fn=collate,generator=torch.Generator().manual_seed(a.seed+1))
    with torch.no_grad():
        for i,groups in enumerate(loader):
            if i==8:break
            for g in groups:
                base.encoder(g['lr'].cuda());records.append((cache.pop('x'),cache.pop('y'),cache['shape']));ids.extend(g['id'])
    h0.remove();h1.remove();assert len(ids)==1024 and len(set(ids))==1024
    # The frozen teacher is discarded before initializing and fitting the candidate.
    del base,block,cache;torch.cuda.empty_cache()
    seed_everything(a.seed);base,_,_,_=official_components();model=NeckRecognizer(base,a.method,a.seed).cuda().eval()
    model.requires_grad_(False);module=model.replacement.requires_grad_(True)
    opt=torch.optim.AdamW(module.parameters(),lr=1e-3,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=300)
    generator=torch.Generator().manual_seed(a.seed+180119);begin=time.monotonic();first=last=None
    with (out/'warmup-events.jsonl').open('x',buffering=1) as stream:
        for step in range(300):
            ix=int(torch.randint(len(records),(1,),generator=generator));x,y,shape=records[ix]
            chosen=torch.randperm(len(x),generator=generator)[:8];x=x[chosen].cuda();y=y[chosen].cuda()
            if a.method=='convglu':module.spatial_shape=shape
            opt.zero_grad(set_to_none=True);prediction=module(x)
            loss=F.mse_loss(prediction,y)/y.square().mean().clamp_min(1e-6)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(module.parameters(),5,error_if_nonfinite=True);opt.step();schedule.step()
            last=float(loss.detach());first=last if first is None else first
            if step%25==0 or step==299:
                row=dict(event='prewarm',step=step+1,normalized_mse=last,lr=opt.param_groups[0]['lr']);stream.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
    if a.method=='convglu':module.spatial_shape=None
    metadata=dict(method=a.method,seed=a.seed,steps=300,train_images=1024,sample_ids=ids,
        sample_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),teacher_sha256=sha(ROOT/'weights/tiny/best.pth'),
        train_only=True,teacher_frozen=True,only_replacement_optimized=True,first_batch_nmse=first,last_batch_nmse=last,
        elapsed_seconds=time.monotonic()-begin,scope='Functional initialization fit; not full official pretraining; extra 300 updates disclosed')
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in module.state_dict().items()},metadata=metadata),out/'prewarm.pth')
    save(out/'prewarm.json',metadata)

if __name__=='__main__':main()
