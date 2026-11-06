"""CCSD-v1: exact CTC GT-vs-confusion margins, not frame or character alignment."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from reproduction.textzoom.data import normalize

def logadd(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    if a<b:a,b=b,a
    return a+math.log1p(math.exp(b-a))

def prefix_beam(log_probs,width=8,token_topk=5):
    """Pruned CTC prefix beam; no LM. Exact CTC rescoring is done separately."""
    if width<1 or token_topk<1:raise ValueError('Positive beam/pruning widths required')
    beam={(): (0.,-math.inf)}
    for lp in np.asarray(log_probs):
        active=sorted(range(1,len(lp)),key=lambda c:float(lp[c]),reverse=True)[:token_topk];next_beam={}
        def add(prefix,blank=None,nonblank=None):
            a,b=next_beam.get(prefix,(-math.inf,-math.inf))
            next_beam[prefix]=(logadd(a,blank) if blank is not None else a,logadd(b,nonblank) if nonblank is not None else b)
        for prefix,(pb,pn) in beam.items():
            total=logadd(pb,pn);add(prefix,blank=total+float(lp[0]))
            for c in set(active)|({prefix[-1]} if prefix else set()):
                score=float(lp[c])
                if prefix and c==prefix[-1]:
                    add(prefix,nonblank=pn+score);add(prefix+(c,),nonblank=pb+score)
                else:add(prefix+(c,),nonblank=total+score)
        beam=dict(sorted(next_beam.items(),key=lambda r:logadd(*r[1]),reverse=True)[:width])
    return [(prefix,logadd(*score)) for prefix,score in sorted(beam.items(),key=lambda r:logadd(*r[1]),reverse=True)]

def decode_beam_pair(pair):return [prefix_beam(x) for x in pair]

def valid_negative(candidate,truth,steps,chars):
    if not candidate or len(candidate)>25 or any(c not in chars for c in candidate):return False
    if not normalize(candidate) or normalize(candidate)==normalize(truth):return False
    if not 1<=Levenshtein.distance(normalize(candidate),normalize(truth))<=2:return False
    needed=len(candidate)+sum(a==b for a,b in zip(candidate,candidate[1:]))
    return needed<=steps

def log_prob(logits,labels,lengths):
    steps=torch.full_like(lengths,logits.shape[1])
    return -F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),labels,steps,lengths,blank=0,reduction='none',zero_infinity=False)

def margin_loss(logits,gt_labels,gt_lengths,negative_labels,negative_lengths,owners,teacher_margins):
    if len(owners)==0:return logits.float().sum()*0,{'candidate_fraction':0.,'mean_candidates':0.,'margin_MAE':0.}
    if owners.dtype!=torch.long or len(owners)!=len(negative_lengths):raise ValueError('Invalid candidate ownership')
    gt=log_prob(logits,gt_labels,gt_lengths)
    neg=log_prob(logits[owners],negative_labels,negative_lengths)
    margins=(gt[owners]-neg)/gt_lengths[owners].clamp_min(1)
    targets=teacher_margins.detach().float()
    if targets.shape!=margins.shape or not torch.isfinite(targets).all() or not torch.isfinite(margins).all():raise ValueError('Nonfinite or mismatched margins')
    values=F.smooth_l1_loss(margins,targets,reduction='none')
    sums=values.new_zeros(len(logits)).scatter_add_(0,owners,values)
    counts=values.new_zeros(len(logits)).scatter_add_(0,owners,torch.ones_like(values))
    loss=(sums/counts.clamp_min(1)).mean()
    stats={'candidate_fraction':float((counts>0).float().mean()),'mean_candidates':float(counts.mean()),'margin_MAE':float((margins-targets).detach().abs().mean()),'teacher_negative_margin_fraction':float((targets<0).float().mean()),'student_negative_margin_fraction':float((margins.detach()<0).float().mean())}
    return loss,stats

def pack_candidates(sample_ids,cache,chars,device):
    from reproduction.textzoom.train import encode
    words=[];owners=[];targets=[]
    for i,key in enumerate(sample_ids):
        for row in cache[key]['negatives']:
            words.append(row['text']);owners.append(i);targets.append(row['teacher_margin'])
    if not words:
        return torch.zeros(0,1,dtype=torch.long,device=device),torch.zeros(0,dtype=torch.long,device=device),torch.zeros(0,dtype=torch.long,device=device),torch.zeros(0,device=device)
    labels,lengths=encode(words,chars,device)
    return labels,lengths,torch.tensor(owners,dtype=torch.long,device=device),torch.tensor(targets,device=device)
