"""Cache fixed teacher residual targets for the training partition only."""
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import encode,ctc,digest
from reproduction.textzoom.agrd import raw_logits,sensitivity,local_match,transport
from reproduction.textzoom.e3_pilot import save,sha
OUT=ROOT/'reproduction/results/textzoom/agrd-training'
CACHE=ROOT/'reproduction/runs/textzoom-agrd/diagnostics/full-targets.pth'

def main():
    seed_everything(20261106);model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda().eval().requires_grad_(False);before=digest(model)
    ds=Pairs('train');targets=torch.empty(len(ds),256,4,32,dtype=torch.float16);ids=[];sums=torch.zeros(256,dtype=torch.float64);squares=sums.clone();count=0;offset=0
    for batch in DataLoader(ds,batch_size=64,shuffle=False,num_workers=4):
        with torch.no_grad():lr=model.encoder(batch['lr'].cuda());hr=model.encoder(batch['hr'].cuda())
        leaf=hr.detach().requires_grad_(True);labels,lengths=encode(batch['train_label'],decode.character,'cuda');logits=raw_logits(model.decoder,leaf)
        gradient=torch.autograd.grad(-(ctc(logits,labels,lengths)*lengths).sum(),leaf)[0]
        aligned,index,_=local_match(lr,hr);target=transport(sensitivity(gradient),index)*(aligned-lr)
        n=len(lr);targets[offset:offset+n]=target.detach().half().cpu();offset+=n;ids+=batch['id']
        values=lr.detach().double();sums+=values.sum((0,2,3)).cpu();squares+=values.square().sum((0,2,3)).cpu();count+=n*128
        if offset%1024==0:print('CACHE',offset,len(ds),flush=True)
    assert offset==len(ds)==16522 and digest(model)==before and all(p.grad is None for p in model.parameters())
    mean=sums/count;scale=(squares/count-mean.square()).clamp_min(1e-8).sqrt()
    payload={'targets':targets,'ids':ids,'feature_mean':mean.float()[None,:,None,None],'feature_scale':scale.float()[None,:,None,None],'teacher_state_sha256':before,'partition':'train'}
    temp=CACHE.with_suffix('.tmp');torch.save(payload,temp);temp.replace(CACHE)
    save(OUT/'cache.json',{'status':'complete','samples':len(ds),'partition':'train_only','teacher_unchanged':True,'target_file':str(CACHE),'target_sha256':sha(CACHE),'definition':'local HR→LR sensitive residual, same as diagnostics; fp16 cached target','no_dev_or_test_targets_used_in_training':True})
if __name__=='__main__':main()
