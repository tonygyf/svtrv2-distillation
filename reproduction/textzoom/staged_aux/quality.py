"""Auxiliary quality curriculum; the primary real-LR branch is never replaced."""
import torch.nn.functional as F

def phase_for(epoch):
    if not 1<=epoch<=30:raise ValueError('Epoch must be in 1..30')
    return (epoch-1)//10+1

def intermediate(hr,fraction):
    if hr.ndim!=4 or not 0<fraction<1:raise ValueError('Expected BCHW and a downsampling fraction')
    h,w=hr.shape[-2:];size=(max(4,round(h*fraction)),max(4,round(w*fraction)))
    if size==(h,w):raise ValueError('Intermediate image was not downsampled')
    small=F.interpolate(hr,size=size,mode='bicubic',align_corners=False,antialias=True)
    return F.interpolate(small,size=(h,w),mode='bicubic',align_corners=False,antialias=True).clamp(-1,1)

def auxiliary_input(hr,lr,epoch,fraction,course='staged'):
    if hr.shape!=lr.shape or hr.ndim!=4:raise ValueError('Expected paired BCHW images')
    phase=phase_for(epoch)
    if course=='constant':return hr,'HR'
    if course!='staged':raise ValueError('Unknown course')
    if phase==1:return hr,'HR'
    if phase==2:return intermediate(hr,fraction),'MR'
    return lr,'LR'
