"""Same sampled CTC transcripts, two reductions; historical sources stay intact."""
import torch
import torch.nn.functional as F


def sequence_terms(student,teacher,samples,generator):
    b,t,c=teacher.shape
    with torch.no_grad():
        paths=torch.multinomial(teacher.float().softmax(-1).reshape(-1,c),samples,replacement=True,generator=generator).reshape(b,t,samples).permute(0,2,1).reshape(b*samples,t)
        keep=paths!=0;keep[:,1:]&=paths[:,1:]!=paths[:,:-1]
        lengths=keep.sum(1);targets=torch.zeros_like(paths)
        targets.scatter_add_(1,(keep.long().cumsum(1)-1).clamp_min(0),paths*keep)
    logits=student.repeat_interleave(samples,0)
    steps=torch.full((len(logits),),logits.shape[1],dtype=torch.long,device=logits.device)
    raw=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),targets,steps,lengths,blank=0,reduction='none',zero_infinity=True)
    repeats=((targets[:,1:]==targets[:,:-1])&(torch.arange(t-1,device=targets.device)[None,:]<lengths[:,None]-1)).sum(1)
    infeasible=int(((lengths+repeats)>student.shape[1]).sum())
    assert infeasible==0,'Sampled teacher transcript cannot be represented by student time steps'
    return ((raw/lengths.clamp_min(1)).reshape(b,samples).mean(1),raw.reshape(b,samples).mean(1),
            dict(sampled_mean_length=float(lengths.float().mean()),sampled_empty=int((lengths==0).sum()),sampled_infeasible=infeasible))


def gradient_metrics(ctc,supervised,old,raw,scale,coefficient):
    def norm(v):return float(v.norm())
    def cosine(a,b):
        denominator=a.norm()*b.norm()
        return float(torch.dot(a,b)/denominator) if denominator>0 else None
    new=raw*scale
    return dict(ctc_grad_norm=norm(ctc),supervised_grad_norm=norm(supervised),
        historical_kd_grad_norm=norm(old),raw_kd_grad_norm=norm(raw),scaled_kd_grad_norm=norm(new),
        historical_kd_ctc_cosine=cosine(old,ctc),scaled_kd_ctc_cosine=cosine(new,ctc),
        historical_kd_supervised_cosine=cosine(old,supervised),scaled_kd_supervised_cosine=cosine(new,supervised),
        historical_scaled_kd_cosine=cosine(old,new),
        effective_scaled_kd_ctc_ratio=coefficient*norm(new)/max(norm(ctc),1e-20),
        effective_scaled_kd_supervised_ratio=coefficient*norm(new)/max(norm(supervised),1e-20))
