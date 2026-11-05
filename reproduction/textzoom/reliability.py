"""Training-only correctness and transcript-probability reliability weights."""
import torch
import torch.nn.functional as F
from reproduction.textzoom.data import normalize
from reproduction.textzoom.evaluate import decode_logits

@torch.no_grad()
def sequence_confidence(logits):
    path=logits.argmax(-1);keep=path!=0;keep[:,1:]&=path[:,1:]!=path[:,:-1]
    lengths=keep.sum(1);targets=torch.zeros_like(path)
    targets.scatter_add_(1,(keep.long().cumsum(1)-1).clamp_min(0),path*keep)
    steps=torch.full_like(lengths,logits.shape[1])
    nll=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),targets,steps,lengths,blank=0,reduction='none',zero_infinity=False)
    return (-nll/lengths.clamp_min(1)).exp().clamp(0,1)

def weighted_mean(values,weights):
    if values.ndim!=1 or weights.shape!=values.shape:raise ValueError('Expected one loss and weight per image')
    weights=weights.detach()
    return (values*weights).sum()/weights.sum().clamp_min(1e-12)

@torch.no_grad()
def reliability(logits,words,chars,mode):
    predictions=decode_logits(logits,chars)
    correct=logits.new_tensor([normalize(p)==normalize(g) for p,g in zip(predictions,words)],dtype=torch.float32)
    if mode=='correct':weights=correct
    elif mode=='confidence':weights=sequence_confidence(logits)
    else:raise ValueError(mode)
    return weights,correct
