"""DLRG candidate: separate CTC occurrence alignment, detached reliability weights."""
import torch
import torch.nn.functional as F
from reproduction.textzoom.reliability import weighted_mean


@torch.no_grad()
def greedy_targets(logits):
    path = logits.argmax(-1)
    keep = path != 0
    keep[:, 1:] &= path[:, 1:] != path[:, :-1]
    lengths = keep.sum(1)
    targets = torch.zeros_like(path)
    targets.scatter_add_(1, (keep.long().cumsum(1)-1).clamp_min(0), path*keep)
    return targets, lengths


@torch.no_grad()
def feasible(labels, lengths, steps):
    positions = torch.arange(max(0, labels.shape[1]-1), device=labels.device)[None]
    repeats = ((labels[:, 1:] == labels[:, :-1]) & (positions < lengths[:, None]-1)).sum(1)
    return lengths+repeats <= steps


@torch.no_grad()
def state_posteriors(logits, labels, lengths):
    """Exact P(CTC occurrence state at t | transcript, logits), including blanks.

    Each row uses the full provided time axis. Different HR/LR time lengths are
    handled by calling this separately. Infeasible transcripts are rejected.
    """
    b, t, c = logits.shape
    if t < 1 or labels.shape[0] != b or lengths.shape != (b,):
        raise ValueError('Invalid CTC batch dimensions')
    if (lengths < 0).any() or (lengths > labels.shape[1]).any():
        raise ValueError('Invalid target lengths')
    if not feasible(labels, lengths, t).all():
        raise ValueError('Transcript has no feasible CTC alignment')
    max_len = int(lengths.max())
    s = 2*max_len+1
    states = torch.zeros(b, s, dtype=torch.long, device=logits.device)
    states[:, 1::2] = labels[:, :max_len]
    pos = torch.arange(s, device=logits.device)[None]
    valid = pos <= 2*lengths[:, None]
    if ((states < 0) | (states >= c)).any() or ((states[:, 1::2] == 0) & (pos[:, 1::2] < 2*lengths[:, None])).any():
        raise ValueError('CTC targets must be nonblank class IDs')
    skip = (pos >= 2) & (states != 0) & (states != states.roll(2, 1)) & valid
    lp = logits.float().log_softmax(-1)
    alpha = torch.full((b, s), -torch.inf, device=logits.device)
    alpha[:, 0] = lp[:, 0, 0]
    if s > 1:
        alpha[:, 1] = lp[:, 0].gather(1, states[:, 1:2]).squeeze(1).masked_fill(lengths == 0, -torch.inf)
    forward = [alpha]
    for k in range(1, t):
        one = F.pad(alpha[:, :-1], (1, 0), value=-torch.inf)
        two = F.pad(alpha[:, :-2], (2, 0), value=-torch.inf) if s > 1 else torch.full_like(alpha, -torch.inf)
        alpha = (torch.logsumexp(torch.stack([alpha, one, two.masked_fill(~skip, -torch.inf)]), 0)
                 + lp[:, k].gather(1, states)).masked_fill(~valid, -torch.inf)
        forward.append(alpha)
    end = (pos == 2*lengths[:, None]) | ((lengths[:, None] > 0) & (pos == 2*lengths[:, None]-1))
    logz = alpha.masked_fill(~end, -torch.inf).logsumexp(1)
    if not torch.isfinite(logz).all():
        raise ValueError('Nonfinite CTC transcript probability')
    beta = torch.full_like(alpha, -torch.inf).masked_fill(end, 0)
    backward = [beta]
    future_skip = F.pad(skip[:, 2:], (0, 2), value=False) if s > 1 else torch.zeros_like(skip)
    for k in range(t-2, -1, -1):
        emitted = lp[:, k+1].gather(1, states)+beta
        one = F.pad(emitted[:, 1:], (0, 1), value=-torch.inf)
        two = F.pad(emitted[:, 2:], (0, 2), value=-torch.inf) if s > 1 else torch.full_like(emitted, -torch.inf)
        beta = torch.logsumexp(torch.stack([emitted, one, two.masked_fill(~future_skip, -torch.inf)]), 0).masked_fill(~valid, -torch.inf)
        backward.append(beta)
    posterior = (torch.stack(forward, 1)+torch.stack(backward[::-1], 1)-logz[:, None, None]).exp()
    return posterior.masked_fill(~valid[:, None], 0), logz


def occurrence_distributions(logits, targets, lengths):
    posterior, _ = state_posteriors(logits.detach(), targets, lengths)
    weights = posterior[:, :, 1::2]
    weights = weights/weights.sum(1, keepdim=True).clamp_min(1e-12)
    return torch.einsum('btl,btc->blc', weights, logits.float().softmax(-1))


def character_loss(student, teacher, sample_weights, reliability=True):
    """Align by teacher transcript occurrence, never by shared frame index.

    Reliability is the teacher pooled probability of its transcript character;
    it is an alignment-conditioned score, not calibrated correctness. Blank
    temporal states are excluded; blank remains a class in the pooled vectors.
    Empty/infeasible transcripts retain supervised CTC and sample KD only.
    """
    teacher = teacher.detach()
    targets, lengths = greedy_targets(teacher)
    valid = (lengths > 0) & feasible(targets, lengths, student.shape[1])
    stats = {'character_valid_fraction': valid.float().mean().detach(),
             'teacher_empty_fraction': (lengths == 0).float().mean().detach(),
             'student_infeasible_fraction': (~feasible(targets, lengths, student.shape[1])).float().mean().detach()}
    if not valid.any():
        return student.float().sum()*0, stats | {'character_reliability_mean': student.new_zeros(())}
    labels, sizes = targets[valid], lengths[valid]
    with torch.no_grad():
        tp = occurrence_distributions(teacher[valid], labels, sizes)
        r = tp.gather(-1, labels[:, :tp.shape[1], None]).squeeze(-1)
        mask = torch.arange(tp.shape[1], device=student.device)[None] < sizes[:, None]
        weights = (r if reliability else torch.ones_like(r))*mask
    sp = occurrence_distributions(student[valid], labels, sizes)
    kl = F.kl_div(sp.clamp_min(1e-8).log(), tp, reduction='none').sum(-1)
    per_image = (kl*weights).sum(1)/weights.sum(1).clamp_min(1e-12)
    result = weighted_mean(per_image, sample_weights[valid])
    stats['character_reliability_mean'] = r[mask].mean().detach()
    return result, stats
