"""Per-image symmetric frame KL, for two stochastic forwards of the same tensor."""
import torch


def symmetric_kl(a,b):
    if a.ndim!=3 or a.shape!=b.shape:raise ValueError('CTC logits must have identical [B,T,C] shape')
    lp=a.float().log_softmax(-1);lq=b.float().log_softmax(-1)
    return (.5*((lp.exp()*(lp-lq)).sum(-1)+(lq.exp()*(lq-lp)).sum(-1))).mean(-1)
