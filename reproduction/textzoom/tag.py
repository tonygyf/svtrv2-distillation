"""Teacher-advantage gating in log probability space; no character alignment."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def truth_nll(logits, targets, lengths):
    """Exact CTC NLL / target length; infeasible/nonfinite targets must not score 1."""
    steps=torch.full_like(lengths,logits.shape[1])
    nll=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),targets,steps,lengths,
                   blank=0,reduction='none',zero_infinity=False)/lengths.clamp_min(1)
    if not torch.isfinite(nll).all():raise ValueError('Nonfinite true-label CTC probability')
    return nll


@torch.no_grad()
def advantage_gate(student_nll, teacher_nll):
    if student_nll.ndim!=1 or student_nll.shape!=teacher_nll.shape:
        raise ValueError('Expected paired per-image length-normalized CTC NLLs')
    if not torch.isfinite(student_nll).all() or not torch.isfinite(teacher_nll).all():
        raise ValueError('Nonfinite CTC score; do not silently turn an invalid loss into confidence')
    # pS/pT = exp(nllT-nllS); clipping before exp prevents overflow.
    return -torch.expm1((teacher_nll.float()-student_nll.float()).clamp_max(0))


def gated_mean(values, confidence, gate):
    if values.ndim!=1 or values.shape!=confidence.shape or values.shape!=gate.shape:
        raise ValueError('Expected one loss, confidence and gate per image')
    # Deliberately keep sum(c), not sum(c*g): the gate can reduce KD strength.
    return (values*confidence.detach()*gate.detach()).sum()/confidence.detach().sum().clamp_min(1e-12)


@torch.no_grad()
def gate_totals(gate, confidence):
    g,c=gate.double(),confidence.double()
    return {'n':len(g),'g_sum':float(g.sum()),'c_sum':float(c.sum()),
            'g2_sum':float(g.square().sum()),'c2_sum':float(c.square().sum()),
            'gc_sum':float((g*c).sum()),'over_half':int((g>.5).sum()),'active':int((g>0).sum())}


def gate_metrics(totals):
    n=totals['n'];vg=max(0,totals['g2_sum']-totals['g_sum']**2/n)
    vc=max(0,totals['c2_sum']-totals['c_sum']**2/n)
    correlation=(totals['gc_sum']-totals['g_sum']*totals['c_sum']/n)/math.sqrt(vg*vc) if vg>1e-12 and vc>1e-12 else None
    return {'gate_mean':totals['g_sum']/n,'gate_over_half_fraction':totals['over_half']/n,
            'gate_active_fraction':totals['active']/n,'gate_confidence_correlation':correlation,
            'effective_kd_multiplier':totals['gc_sum']/max(totals['c_sum'],1e-12)}


def decision(cer_percent, accuracy_percent):
    if cer_percent>19.9 or accuracy_percent<66.4:return 'stop'
    if cer_percent<=19.5 and accuracy_percent>=66.8:return 'repeat_candidate'
    if 19.5<cer_percent<=19.9:return 'borderline'
    return 'boundary_inconclusive'
