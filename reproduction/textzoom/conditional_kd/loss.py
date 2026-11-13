"""Select individual teacher transcripts that improve on the current student."""
import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein


def collapse(path):
    return [k for t,k in enumerate(path) if k!=0 and (t==0 or k!=path[t-1])]


@torch.no_grad()
def better_targets(targets,lengths,student_paths,labels,label_lengths,samples):
    truth=[r[:n] for r,n in zip(labels.cpu().tolist(),label_lengths.cpu().tolist())]
    current=[Levenshtein.distance(collapse(p),g) for p,g in zip(student_paths.cpu().tolist(),truth)]
    candidates=[r[:n] for r,n in zip(targets.cpu().tolist(),lengths.cpu().tolist())]
    errors=[Levenshtein.distance(r,truth[i//samples]) for i,r in enumerate(candidates)]
    gate=targets.new_tensor([e<current[i//samples] for i,e in enumerate(errors)],dtype=torch.float32)
    return gate.reshape(-1,samples),current


def sequence_kd(student,teacher,labels,label_lengths,samples,generator,mode='conditional'):
    if mode not in ['conditional','historical']:raise ValueError(mode)
    b,t,c=teacher.shape
    with torch.no_grad():
        paths=torch.multinomial(teacher.float().softmax(-1).reshape(-1,c),samples,replacement=True,generator=generator).reshape(b,t,samples).permute(0,2,1).reshape(b*samples,t)
        keep=paths!=0;keep[:,1:]&=paths[:,1:]!=paths[:,:-1]
        lengths=keep.sum(1);targets=torch.zeros_like(paths)
        targets.scatter_add_(1,(keep.long().cumsum(1)-1).clamp_min(0),paths*keep)
        gate,errors=better_targets(targets,lengths,student.detach().argmax(-1),labels,label_lengths,samples)
        if mode=='historical':gate=torch.ones_like(gate)
    logits=student.repeat_interleave(samples,0)
    steps=torch.full((len(logits),),logits.shape[1],dtype=torch.long,device=logits.device)
    repeats=((targets[:,1:]==targets[:,:-1])&(torch.arange(t-1,device=targets.device)[None,:]<lengths[:,None]-1)).sum(1)
    assert not ((lengths+repeats)>student.shape[1]).any(),'Teacher transcript infeasible at student time length'
    raw=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),targets,steps,lengths,blank=0,reduction='none',zero_infinity=True)
    terms=(raw/lengths.clamp_min(1)).reshape(b,samples)
    # Keep the original K and confidence denominators: rejection reduces KD strength.
    filtered=(terms*gate).mean(1)
    stats=dict(accepted_fraction=gate.mean(1),active_fraction=gate.any(1).float(),
        student_correct_fraction=student.new_tensor([e==0 for e in errors],dtype=torch.float32),
        student_edit_mean=student.new_tensor(errors,dtype=torch.float32),
        historical_kd=terms.mean(1).detach())
    return filtered,stats
