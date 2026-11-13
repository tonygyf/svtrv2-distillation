"""Preserve historical sequence KD and transfer an alignment-free CTC moment."""
import torch
import torch.nn.functional as F
from reproduction.textzoom.length_intervention.loss import sequence_terms


def expected_length(logits):
    # A nonblank starts a collapsed character iff the preceding path symbol differs.
    probability=logits.float().softmax(-1)[...,1:]
    previous=F.pad(probability[:,:-1],(0,0,1,0))
    return (probability*(1-previous)).sum((1,2))


def moment_terms(student,teacher):
    target=expected_length(teacher.detach())
    prediction=expected_length(student)
    return F.smooth_l1_loss(prediction,target,reduction='none',beta=1.),prediction,target


def gradient_metrics(ctc,supervised,old,moment,beta,gamma,coefficient):
    combined=beta*(old+gamma*moment)
    def norm(v):return float(v.norm())
    def cosine(a,b):
        denominator=a.norm()*b.norm()
        return float(torch.dot(a,b)/denominator) if denominator>0 else None
    return dict(ctc_grad_norm=norm(ctc),supervised_grad_norm=norm(supervised),
        historical_kd_grad_norm=norm(old),moment_grad_norm=norm(moment),combined_kd_grad_norm=norm(combined),
        historical_moment_dot=float(torch.dot(old,moment)),
        historical_moment_cosine=cosine(old,moment),historical_kd_ctc_cosine=cosine(old,ctc),
        combined_kd_ctc_cosine=cosine(combined,ctc),combined_kd_supervised_cosine=cosine(combined,supervised),
        effective_combined_kd_ctc_ratio=coefficient*norm(combined)/max(norm(ctc),1e-20))
