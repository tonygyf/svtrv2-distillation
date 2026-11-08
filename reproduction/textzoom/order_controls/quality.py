"""Training-only quality-order controls with exact per-image domain exposure."""
import numpy as np
import torch
from reproduction.textzoom.staged_aux.quality import intermediate,phase_for
DOMAINS=('HR','MR','LR')

def balanced_schedule(sample_ids,seed):
    if len(set(sample_ids))!=len(sample_ids):raise ValueError('Training sample IDs must be unique')
    base=np.tile(np.repeat(np.arange(3,dtype=np.int8),10),(len(sample_ids),1))
    table=np.random.default_rng(seed+20261108).permuted(base,axis=1)
    assert all(np.all((table==k).sum(1)==10) for k in range(3))
    return {key:i for i,key in enumerate(sample_ids)},table

def auxiliary_input(hr,lr,epoch,fraction,course,sample_ids,lookup,table):
    phase=phase_for(epoch)
    if course=='forward':domain=phase-1
    elif course=='reverse':domain=3-phase
    elif course=='mr':domain=1
    elif course=='mixed':domain=None
    else:raise ValueError('Unknown order control')
    if hr.shape!=lr.shape or len(hr)!=len(sample_ids):raise ValueError('Paired image/sample shapes differ')
    if domain is not None:
        value=hr if domain==0 else intermediate(hr,fraction) if domain==1 else lr
        return value,{k:(len(hr) if i==domain else 0) for i,k in enumerate(DOMAINS)},DOMAINS[domain]
    ids=[lookup[key] for key in sample_ids];types=table[ids,epoch-1]
    out=hr.clone()
    for value in [1,2]:
        mask=torch.as_tensor(types==value,device=hr.device)
        if mask.any():out[mask]=intermediate(hr[mask],fraction) if value==1 else lr[mask]
    return out,{k:int((types==i).sum()) for i,k in enumerate(DOMAINS)},'Mixed'
