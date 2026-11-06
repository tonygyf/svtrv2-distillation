"""Two independent, fixed-budget supervised interventions; no teacher or KD."""
import torch

def phase(step):
    if not 0<=step<3900:raise ValueError('Expected zero-based training step in [0,3900)')
    return 1 if step<1950 else 2 if step<2925 else 3

def alpha(epoch,epochs=30):
    if not 1<=epoch<=epochs or epochs<2:raise ValueError('Invalid curriculum epoch')
    return (epochs-epoch)/(epochs-1)

def mix(hr,lr,amount):
    if hr.shape!=lr.shape or not 0<=amount<=1:raise ValueError('Matching pairs and weight in [0,1] required')
    if amount==0:return lr
    if amount==1:return hr
    return amount*hr+(1-amount)*lr

def group(name):
    if name.startswith('encoder.'):return 'encoder'
    if name.startswith('decoder.fc.'):return 'head'
    if name.startswith('decoder.'):return 'aggregation'
    raise ValueError('Unmapped parameter: '+name)

def configure(model,stage):
    if stage not in [1,2,3]:raise ValueError(stage)
    model.train()
    for name,p in model.named_parameters():
        active=stage==1 or (stage==2 and group(name)!='encoder') or group(name)=='head'
        p.requires_grad_(active)
        if not active:p.grad=None
    if stage>=2:model.encoder.eval()
    if stage==3:
        # Keep decoder.training=True: this decoder returns probabilities in eval mode.
        model.decoder.w_atten_block.eval();model.decoder.fc_kv.eval()
    return {g:sum(p.numel() for n,p in model.named_parameters() if group(n)==g and p.requires_grad) for g in ['encoder','aggregation','head']}

def state_groups(model):
    import hashlib
    hashes={g:hashlib.sha256() for g in ['encoder','aggregation','head']}
    for name,value in model.state_dict().items():
        h=hashes[group(name)];h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return {g:h.hexdigest() for g,h in hashes.items()}
