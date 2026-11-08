"""Training-only, one-epoch-lag quality assignment with matched global exposure."""
import numpy as np
import torch
import torch.nn.functional as F
from reproduction.textzoom.staged_aux.quality import intermediate

DOMAINS=('HR','MR','LR')

def assign_quality(scores,seed,epoch,policy):
    scores=np.asarray(scores,dtype=np.float64)
    if scores.ndim!=1 or len(scores)==0 or policy not in ['rank','shuffle'] or not 1<=epoch<=30:raise ValueError('Invalid assignment inputs')
    rng=np.random.default_rng(seed*100003+epoch+20261108);order=rng.permutation(len(scores))
    valid=np.isfinite(scores)
    # Unsupported CTC targets are unknown difficulty, never zero-loss/easy samples.
    filled=np.where(valid,scores,np.median(scores[valid]) if valid.any() else 0.)
    if policy=='rank':order=order[np.argsort(-filled[order],kind='stable')]
    counts=np.full(3,len(scores)//3)
    for j in range(len(scores)%3):counts[(epoch-1+j)%3]+=1
    result=np.empty(len(scores),dtype=np.int8);start=0
    for k,count in enumerate(counts):result[order[start:start+count]]=k;start+=count
    return result

@torch.no_grad()
def training_difficulty(logits,targets,lengths):
    repeats=((targets[:,1:]==targets[:,:-1])&(torch.arange(targets.shape[1]-1,device=targets.device)[None,:]<lengths[:,None]-1)).sum(1)
    valid=(lengths>0)&(lengths+repeats<=logits.shape[1])
    nll=F.ctc_loss(logits.detach().float().log_softmax(-1).transpose(0,1),targets,
        torch.full((len(logits),),logits.shape[1],dtype=torch.long),lengths,blank=0,reduction='none',zero_infinity=False)
    if not torch.isfinite(nll[valid]).all():raise FloatingPointError('Finite feasible CTC difficulty required')
    score=nll/lengths.clamp_min(1);score[~valid]=float('nan')
    return score.cpu().numpy(),valid.cpu().numpy()

def auxiliary_view(hr,lr,assignment,fraction):
    if hr.shape!=lr.shape or len(assignment)!=len(lr):raise ValueError('Pair/assignment mismatch')
    assignment=torch.as_tensor(assignment,device=lr.device)
    if not ((assignment>=0)&(assignment<=2)).all():raise ValueError('Unknown quality domain')
    result=lr.clone()
    for k in [0,1]:
        mask=assignment==k
        if mask.any():result[mask]=hr[mask] if k==0 else intermediate(hr[mask],fraction)
    return result,{name:int((assignment==k).sum()) for k,name in enumerate(DOMAINS)}
