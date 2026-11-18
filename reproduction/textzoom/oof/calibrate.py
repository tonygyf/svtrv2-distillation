"""Freeze a single MR scale using only train-image teacher CTC difficulty."""
import argparse
import torch
from torch.utils.data import DataLoader,Subset
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.train import ctc,digest
from reproduction.textzoom.aligned.components import collate
from .data import FoldPairs
from .split import OUT
from reproduction.textzoom.e3_pilot import save,sha
from reproduction.textzoom.staged_aux.quality import intermediate


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,required=True,choices=range(5))
    fold=parser.parse_args().fold
    seed_everything(20261108)
    teacher,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth');teacher=teacher.cuda().eval().requires_grad_(False);initial=digest(teacher);cache={}
    hook=teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
    fractions=[.5,.375,.25,.1875,.15625,.125]
    totals={key:dict(sum=0.,samples=0) for key in ['HR','LR']+fractions};excluded=[]
    data=FoldPairs(fold,True,augment=False);ids=torch.randperm(len(data),generator=torch.Generator().manual_seed(20261108))[:1024].tolist()
    for groups in DataLoader(Subset(data,ids),batch_size=128,num_workers=4,collate_fn=collate):
        for g in groups:
            hr,lr=g['hr'].cuda(),g['lr'].cuda();labels,lengths=g['labels'][-2].cuda(),g['labels'][-1].cuda()
            results={};feasible=None
            for key in totals:
                x=hr if key=='HR' else lr if key=='LR' else intermediate(hr,key)
                with torch.autocast('cuda',dtype=torch.bfloat16):teacher(x)
                logits=cache.pop('logits');results[key]=ctc(logits,labels,lengths)
                if feasible is None:
                    repeats=((labels[:,1:]==labels[:,:-1])&(torch.arange(labels.shape[1]-1,device='cuda')[None,:]<lengths[:,None]-1)).sum(1)
                    feasible=(lengths+repeats)<=logits.shape[1]
                    excluded.extend(k for k,ok in zip(g['id'],feasible.tolist()) if not ok)
            for key,values in results.items():
                assert torch.isfinite(values).all();totals[key]['sum']+=float(values[feasible].sum());totals[key]['samples']+=int(feasible.sum())
    means={key:v['sum']/v['samples'] for key,v in totals.items()};lo,hi=means['HR'],means['LR'];assert hi>lo,'No HR/LR average difficulty gap'
    target=(lo+hi)/2;eligible=[f for f in fractions if lo<means[f]<hi];assert eligible,'No intermediate candidate between HR/LR'
    chosen=min(eligible,key=lambda f:abs(means[f]-target));hook.remove();assert digest(teacher)==initial and all(p.grad is None for p in teacher.parameters())
    save(OUT/f'mr-fold{fold}.json',dict(status='complete',partition='train_only',fold=fold,folds_sha256=sha(OUT/'folds.json'),sample_ids=[f"{data.items[i][0]}/{data.items[i][1]['index']:09d}" for i in ids],seed=20261108,requested_samples=1024,valid_samples=totals['HR']['samples'],excluded_infeasible_ids=excluded,criterion='closest teacher mean normalized GT CTC to midpoint HR/LR; strict mean HR<MR<LR; no development selection',candidate_fractions=fractions,selected_fraction=chosen,target_CTC=target,mean_CTC={str(k):v for k,v in means.items()},teacher_sha256=initial,teacher_unchanged=True,checkpoint_sha256=sha(ROOT/'weights/tiny/best.pth'),scope='average train-subset difficulty; no claim every pair is ordered or equivalent to test easy/medium/hard'))
    print('SELECTED_MR',chosen,means,flush=True)
if __name__=='__main__':main()
