"""Single CCSD candidate, unchanged Tiny inference and E1 matched optimization."""
import argparse,json,math,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import digest,encode,ctc,validate
from reproduction.textzoom.ccsd import pack_candidates,margin_loss
CACHE=ROOT/'reproduction/runs/textzoom-ccsd/diagnostics/candidates.jsonl'
def read_cache():return {r['sample_id']:r for r in map(json.loads,CACHE.read_text().splitlines())}
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--lambda-e',type=float,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--smoke-steps',type=int,default=0);a=p.parse_args()
    if a.lambda_e<0:raise ValueError('Nonnegative lambda required')
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True);cache=read_cache();model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda();initial=digest(model)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05);epochs=1 if a.smoke_steps else 30;scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs*130)
    train=Pairs('train');dev=DataLoader(Pairs('dev'),batch_size=128,num_workers=4,shuffle=False)
    config=vars(a)|{'method':'CCSD-v1','teacher':None,'teacher_target':'official Tiny HR exact CTC GT-negative margins, offline','student_initial_sha256':initial,'epochs':epochs,'batch_size':128,'lr':1e-4,'weight_decay':.05,'train_samples':16522,'dev_samples':837,'loss':'CTC + lambda_e per-image mean Huber of length-normalized GT-vs-negative CTC margin differences','selection':'Last fixed3900 primary; Best earliest maximum dev word accuracy','input_protocol':'RGB bicubic 32x128 [-1,1]','inference':'unchanged Tiny greedy CTC, LR only; no candidates or teacher'}
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config
    else:(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    start=1;step=0;best=-1
    if (out/'last.pth').exists() and not a.smoke_steps:
        d=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(d['state_dict']);opt.load_state_dict(d['optimizer']);scheduler.load_state_dict(d['scheduler']);step=d['global_step'];start=d['epoch']+1;best=d['best_dev_accuracy'];torch.set_rng_state(d['rng_torch']);torch.cuda.set_rng_state_all(d['rng_cuda']);random.setstate(d['rng_python']);np.random.set_state(d['rng_numpy'])
    log=(out/'events.jsonl').open('a',buffering=1)
    def emit(r):log.write(json.dumps(r)+'\n');print(json.dumps(r),flush=True)
    for epoch in range(start,epochs+1):
        loader=DataLoader(train,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(a.seed+epoch),num_workers=4,persistent_workers=True);model.train();beg=time.monotonic()
        for index,b in enumerate(loader):
            labels,lengths=encode(b['train_label'],decode.character,'cuda');opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(b['lr'].cuda())
            supervised=ctc(logits,labels,lengths).mean();extra={};distill=supervised.new_zeros(())
            if a.lambda_e:distill,extra=margin_loss(logits,labels,lengths,*pack_candidates(b['id'],cache,decode.character,'cuda'))
            loss=supervised+a.lambda_e*distill
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CCSD loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();scheduler.step();step+=1
            if step%10==0 or a.smoke_steps:emit({'event':'train','step':step,'epoch':epoch,'loss':float(loss.detach()),'ctc_loss':float(supervised.detach()),'margin_loss':float(distill.detach()),'margin_term':float((a.lambda_e*distill).detach()),'lambda_e':a.lambda_e,'lr':opt.param_groups[0]['lr'],'grad_norm':float(norm),**extra})
            if a.smoke_steps and index+1>=a.smoke_steps:break
        metric=validate(model,decode,dev,'lr',compute_cer=True);improved=metric['accuracy']>best;best=max(best,metric['accuracy']);emit({'event':'validation','epoch':epoch,'step':step,'metrics':metric,'epoch_seconds':time.monotonic()-beg})
        payload={'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'global_step':step,'best_dev_accuracy':best,'config':config,'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    (out/'completed.json').write_text(json.dumps({'method':'CCSD-v1','seed':a.seed,'epochs':epochs,'global_step':step,'smoke':bool(a.smoke_steps),'student_initial_sha256':initial,'student_updated':digest(model)!=initial,'target_teacher_offline_frozen':True,'parameters':sum(p.numel() for p in model.parameters()),'inference':'original Tiny LR greedy CTC'},indent=2)+'\n');log.close()
if __name__=='__main__':main()
