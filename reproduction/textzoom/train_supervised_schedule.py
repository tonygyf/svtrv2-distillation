"""Frozen E1 protocol with either progressive freezing or paired pixel curriculum."""
import argparse,json,math,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import digest,encode,ctc,validate
from reproduction.textzoom.supervised_schedules import phase,alpha,mix,configure,state_groups,group

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['E1','E1-SW','E1-C'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);a=p.parse_args()
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda();initial=digest(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05)
    train=Pairs('train');dev=DataLoader(Pairs('dev'),batch_size=128,num_workers=4,shuffle=False)
    batches=math.ceil(len(train)/128);assert batches==130
    epochs=1 if a.smoke_steps else 30
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs*batches)
    config=vars(a)|{'student_initial_sha256':initial,'teacher':None,'KD':False,'epochs':epochs,'batch_size':128,'lr':1e-4,'weight_decay':.05,'train_samples':len(train),'dev_samples':len(dev.dataset),'input_protocol':'RGB bicubic 32x128 [-1,1]','selection':'fixed Last primary; Best earliest maximum dev word accuracy','schedule':'all 1950; freeze encoder 975; head-only 975' if a.method=='E1-SW' else 'alpha=(30-epoch)/29; HR to LR' if a.method=='E1-C' else 'E1 unchanged'}
    cfgpath=out/'config.json'
    if cfgpath.exists():assert json.loads(cfgpath.read_text())==config,'Resume configuration changed'
    else:cfgpath.write_text(json.dumps(config,indent=2)+'\n')
    start=1;step=0;best=-1;frozen={};exposures=0
    if (out/'last.pth').exists() and not a.smoke_steps:
        d=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(d['state_dict']);optimizer.load_state_dict(d['optimizer']);scheduler.load_state_dict(d['scheduler']);start=d['epoch']+1;step=d['global_step'];best=d['best_dev_accuracy'];frozen=d['frozen'];exposures=d['exposures'];torch.set_rng_state(d['rng_torch']);torch.cuda.set_rng_state_all(d['rng_cuda']);random.setstate(d['rng_python']);np.random.set_state(d['rng_numpy'])
    log=(out/'events.jsonl').open('a',buffering=1)
    def emit(r):log.write(json.dumps(r)+'\n');print(json.dumps(r),flush=True)
    for epoch in range(start,epochs+1):
        generator=torch.Generator().manual_seed(a.seed+epoch)
        loader=DataLoader(train,batch_size=128,shuffle=True,generator=generator,num_workers=4,persistent_workers=True)
        stage=None;beg=time.monotonic();amount=alpha(epoch,30) if a.method=='E1-C' else 0.
        for index,batch in enumerate(loader):
            target=phase(step) if a.method=='E1-SW' else 1
            if target!=stage:
                hashes=state_groups(model)
                assert all(hashes[g]==v for g,v in frozen.items()),'Frozen parameters/buffers changed'
                if target>=2:frozen.setdefault('encoder',hashes['encoder'])
                if target==3:frozen.setdefault('aggregation',hashes['aggregation'])
                active=configure(model,target);stage=target
                emit({'event':'stage','epoch':epoch,'step':step,'stage':stage,'active_parameters':active,'hr_alpha':amount})
            lr=batch['lr'].cuda();x=mix(batch['hr'].cuda(),lr,amount) if a.method=='E1-C' else lr
            labels,lengths=encode(batch['train_label'],decode.character,'cuda');optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
            loss=ctc(logits,labels,lengths).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step();scheduler.step();step+=1;exposures+=len(lr)
            if step%10==0 or a.smoke_steps:emit({'event':'train','step':step,'epoch':epoch,'stage':stage,'hr_alpha':amount,'loss':float(loss),'ctc_loss':float(loss),'kd_loss':0.,'lr':optimizer.param_groups[0]['lr'],'grad_norm':float(norm)})
            if a.smoke_steps and index+1>=a.smoke_steps:break
        metric=validate(model,decode,dev,'lr',compute_cer=True);improved=metric['accuracy']>best;best=max(best,metric['accuracy']);emit({'event':'validation','step':step,'epoch':epoch,'metrics':metric,'epoch_seconds':time.monotonic()-beg})
        hashes=state_groups(model);assert all(hashes[g]==v for g,v in frozen.items())
        payload={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'global_step':step,'best_dev_accuracy':best,'config':config,'frozen':frozen,'exposures':exposures,'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
            tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    expected={'encoder':1950,'aggregation':2925,'head':3900} if a.method=='E1-SW' else {g:3900 for g in ['encoder','aggregation','head']}
    steps={g:sorted({int(optimizer.state[p]['step']) for n,p in model.named_parameters() if group(n)==g}) for g in expected}
    if not a.smoke_steps:assert step==3900 and exposures==len(train)*30 and all(steps[g]==[v] for g,v in expected.items())
    final={'status':'complete','method':a.method,'seed':a.seed,'global_step':step,'epochs':epochs,'exposures':exposures,'student_initial_sha256':initial,'teacher':None,'kd_used':False,'frozen_groups_verified':list(frozen),'optimizer_steps_by_group':steps,'best_dev_accuracy':best}
    (out/'completed.json').write_text(json.dumps(final,indent=2)+'\n');log.close()
if __name__=='__main__':main()
