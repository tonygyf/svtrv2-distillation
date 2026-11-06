"""E6 changes only student input quality; the HR teacher and E3-B loss stay fixed."""
import torch.nn.functional as F
MR_SIZE=(6,24)

def stagewise_input(hr,lr,epoch):
    if not 1<=epoch<=30:raise ValueError('Epoch outside fixed 30-epoch protocol')
    if hr.shape!=lr.shape or hr.ndim!=4:raise ValueError('Paired BCHW tensors required')
    if epoch<=10:return hr
    if epoch>=21:return lr
    return F.interpolate(F.interpolate(hr,size=MR_SIZE,mode='bicubic',align_corners=False,antialias=True),size=hr.shape[-2:],mode='bicubic',align_corners=False,antialias=True).clamp(-1,1)
