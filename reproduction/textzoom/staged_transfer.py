"""Fixed three-domain curriculum and frozen stage-boundary teacher relay."""
import copy
import torch
import torch.nn.functional as F
MID_SIZES=((7,28),(5,20))

def phase(epoch):
    if not 1<=epoch<=30:raise ValueError('Epoch must be in1..30')
    return (epoch-1)//10+1

def domain(hr,lr,level):
    if hr.shape!=lr.shape or hr.ndim!=4:raise ValueError('Matching paired BCHW tensors required')
    if level==0:return hr
    if level==3:return lr
    if level not in [1,2]:raise ValueError(level)
    size=MID_SIZES[level-1]
    down=F.interpolate(hr,size=size,mode='bicubic',align_corners=False,antialias=True)
    return F.interpolate(down,size=hr.shape[-2:],mode='bicubic',align_corners=False,antialias=True).clamp(-1,1)

def guidance_level(method,stage):
    if method=='C-FixedKD':return 0
    if method=='C-RelayKD':return stage-1
    if method=='C-Sup':return None
    raise ValueError(method)

def frozen_copy(model):
    teacher=copy.deepcopy(model).eval().requires_grad_(False)
    teacher.zero_grad(set_to_none=True)
    return teacher
