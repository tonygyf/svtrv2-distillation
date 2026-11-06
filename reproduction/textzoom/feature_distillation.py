"""Final encoder spatial-feature cosine distillation, teacher detached."""
import torch
import torch.nn.functional as F

def per_image_cosine(student,teacher):
    teacher=teacher.detach().float();student=student.float()
    if student.ndim!=teacher.ndim or student.ndim not in [3,4] or student.shape[0]!=teacher.shape[0]:
        raise ValueError('Expected matching B,T,C or B,C,H,W feature layouts')
    if student.ndim==4:
        if student.shape[1]!=teacher.shape[1]:raise ValueError('Feature channels differ; no projection is part of this candidate')
        if student.shape[2:]!=teacher.shape[2:]:teacher=F.interpolate(teacher,size=student.shape[2:],mode='bilinear',align_corners=False)
        return (1-F.cosine_similarity(student,teacher,dim=1,eps=1e-8)).flatten(1).mean(1)
    if student.shape[2]!=teacher.shape[2]:raise ValueError('Feature channels differ')
    if student.shape[1]!=teacher.shape[1]:teacher=F.interpolate(teacher.transpose(1,2),size=student.shape[1],mode='linear',align_corners=False).transpose(1,2)
    return (1-F.cosine_similarity(student,teacher,dim=-1,eps=1e-8)).mean(1)

def weighted_feature_loss(student,teacher,weights):
    values=per_image_cosine(student,teacher);weights=weights.detach()
    if values.shape!=weights.shape:raise ValueError('Expected one weight per paired image')
    return (weights*values).sum()/(weights.sum()+1e-6)
