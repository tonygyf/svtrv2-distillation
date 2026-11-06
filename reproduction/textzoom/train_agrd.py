"""AGRD-v1: CTC plus cached recognition-sensitive residual regression, LR-only student."""
import argparse,json,math,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import digest,encode,ctc,validate
from reproduction.textzoom.agrd import ResidualProbe

class Compensated(torch.nn.Module):
    def __init__(self,backbone,mean,scale,seed,disabled=False):
        super().__init__();self.backbone=backbone
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(seed+60000);self.residual=ResidualProbe().cuda()
        self.register_buffer('feature_mean',mean.cuda());self.register_buffer('feature_scale',scale.cuda());self.disabled=disabled;self.prediction=None
    def forward(self,x):
        features=self.backbone.encoder(x)
        if self.disabled:self.prediction=torch.zeros_like(features);return self.backbone.decoder(features)
        self.prediction=self.residual((features-self.feature_mean)/self.feature_scale)
        return self.backbone.decoder(features+self.prediction)

def build(seed,cache,disabled=False):
    seed_everything(seed);backbone,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');backbone=backbone.cuda();model=Compensated(backbone,cache['feature_mean'],cache['feature_scale'],seed,disabled)
    return model,decode

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--lambda-r',type=float,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--smoke-steps',type=int,default=0);p.add_argument('--disabled',action='store_true');a=p.parse_args()
    cache=torch.load(ROOT/'reproduction/runs/textzoom-agrd/diagnostics/full-targets.pth',map_location='cpu',weights_only=False);lookup={k:i for i,k in enumerate(cache['ids'])}
    model,decode=build(a.seed,cache,a.disabled);initial=digest(model.backbone);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    train=Pairs('train');dev=DataLoader(Pairs('dev'),batch_size=128,shuffle=False,num_workers=4);epochs=1 if a.smoke_steps else 30;batches=130
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs*batches)
    config=vars(a)|{'method':'AGRD-v1','teacher':None,'teacher_target':'fixed official Tiny offline HR/LR sensitive residual','student_initial_sha256':initial,'epochs':epochs,'batch_size':128,'lr':1e-4,'weight_decay':.05,'train_samples':16522,'dev_samples':837,'KD':'cached feature residual target only; no E3-B/DLRG/sequence KD','inference':'LR-only backbone encoder + residual predictor + original decoder','residual_parameters':sum(p.numel() for p in model.residual.parameters()),'selection':'fixed Last CER primary; Best earliest dev word accuracy maximum'}
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config
    else:(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    step=0;start=1;best=-1
    if (out/'last.pth').exists() and not a.smoke_steps:
        d=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(d['state_dict']);optimizer.load_state_dict(d['optimizer']);scheduler.load_state_dict(d['scheduler']);step=d['global_step'];start=d['epoch']+1;best=d['best_dev_accuracy'];torch.set_rng_state(d['rng_torch']);torch.cuda.set_rng_state_all(d['rng_cuda']);random.setstate(d['rng_python']);np.random.set_state(d['rng_numpy'])
    log=(out/'events.jsonl').open('a',buffering=1)
    def emit(r):log.write(json.dumps(r)+'\n');print(json.dumps(r),flush=True)
    for epoch in range(start,epochs+1):
        loader=DataLoader(train,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(a.seed+epoch),num_workers=4,persistent_workers=True);model.train();beg=time.monotonic()
        for index,b in enumerate(loader):
            labels,lengths=encode(b['train_label'],decode.character,'cuda');optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(b['lr'].cuda())
            supervised=ctc(logits,labels,lengths).mean();target=cache['targets'][[lookup[k] for k in b['id']]].cuda().float()
            residual=supervised.new_zeros(()) if a.disabled else torch.nn.functional.smooth_l1_loss(model.prediction.float(),target)
            loss=supervised+a.lambda_r*residual
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite AGRD loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step();scheduler.step();step+=1
            if step%10==0 or a.smoke_steps:emit({'event':'train','step':step,'epoch':epoch,'loss':float(loss.detach()),'ctc_loss':float(supervised.detach()),'residual_loss':float(residual.detach()),'residual_term':float((a.lambda_r*residual).detach()),'lambda_r':a.lambda_r,'lr':optimizer.param_groups[0]['lr'],'grad_norm':float(norm)})
            if a.smoke_steps and index+1>=a.smoke_steps:break
        metrics=validate(model,decode,dev,'lr',compute_cer=True);improved=metrics['accuracy']>best;best=max(best,metrics['accuracy']);emit({'event':'validation','epoch':epoch,'step':step,'metrics':metrics,'epoch_seconds':time.monotonic()-beg})
        payload={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'global_step':step,'best_dev_accuracy':best,'config':config,'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
            tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    (out/'completed.json').write_text(json.dumps({'method':'AGRD-v1','seed':a.seed,'epochs':epochs,'global_step':step,'smoke':bool(a.smoke_steps),'teacher_unchanged':True,'target_teacher_offline_frozen':True,'student_initial_sha256':initial,'student_updated':digest(model.backbone)!=initial,'parameters':sum(p.numel() for p in model.parameters()),'inference':'LR only; no teacher/HR/GT'},indent=2)+'\n');log.close()
if __name__=='__main__':main()
