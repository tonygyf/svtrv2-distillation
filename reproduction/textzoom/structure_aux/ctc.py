"""DCTC reference-rule adaptation (Zhang et al., AAAI 2024).

Independent implementation of detached CTC-gradient alignment; no teacher or
second-order CTC derivative. Public upstream reference is recorded in protocol.
"""
import torch
import torch.nn.functional as F


def dctc_aux(logits, targets, lengths):
    b, t, _ = logits.shape
    repeats = ((targets[:, 1:] == targets[:, :-1]) &
               (torch.arange(targets.shape[1]-1, device=targets.device)[None] < lengths[:, None]-1)).sum(1)
    keep = (lengths > 0) & (lengths+repeats <= t)
    result = logits.float().sum((1, 2))*0
    if not keep.any():
        return result
    with torch.enable_grad(), torch.autocast('cuda', enabled=False):
        detached = logits[keep].detach().float().log_softmax(-1).transpose(0, 1).contiguous().requires_grad_()
        il = torch.full((int(keep.sum()),), t, dtype=torch.long, device=logits.device)
        probe = F.ctc_loss(detached, targets[keep], il, lengths[keep], blank=0,
                           reduction='sum', zero_infinity=True)
        gradient, = torch.autograd.grad(probe, detached)
    classes = (gradient/detached.detach().exp().clamp_min(1e-8)).argmin(-1).transpose(0, 1)
    ce = F.cross_entropy(logits[keep].float().transpose(1, 2), classes, reduction='none').sum(1)
    return result.index_copy(0, keep.nonzero().flatten(), ce)
