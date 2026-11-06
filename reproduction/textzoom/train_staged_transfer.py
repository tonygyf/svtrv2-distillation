"""Matched3900 updates, controlled inputs, and optional frozen teacher relay."""
import argparse,json,math,random,time
import numpy as np
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.train import digest,encode,ctc,sequence_kd,validate
from reproduction.textzoom.staged_transfer import phase,domain,guidance_level,frozen_copy

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['C-Sup','C-FixedKD','C-RelayKD'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);p.add_argument('--direct',action='store_true');a=p.parse_args()
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True);model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda();initial=digest(model)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05);epochs=1 if a.smoke_steps else 30;scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs*130)
    train=Pairs('train');dev=DataLoader(Pairs('dev'),batch_size=128,shuffle=False,num_workers=4)
    config=vars(a)|{'student_initial_sha256':initial,'epochs':epochs,'batch_size':128,'lr':1e-4,'weight_decay':.05,'train_samples':16522,'dev_samples':837,'samples':4,'kd_weight':0. if a.method=='C-Sup' else 1.,'input_protocol':'RGB bicubic32x128; synthetic intermediate HR down/up7x28 then5x20; final actual LR','selection':'fixedLast3900 primary; Best earliest maximum dev word accuracy','teacher_refresh':'copy fixed stage Last at steps1300,2600' if a.method=='C-RelayKD' else 'initial official Tiny frozen' if a.method=='C-FixedKD' else 'no teacher'}
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config
    else:(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    teacher=None;teacher_hash=None;hook=None;cache={};start=1;step=0;best=-1;active_stage=0;history=[];boundaries={};exposures=0
    if (out/'last.pth').exists() and not a.smoke_steps:
        d=torch.load(out/'last.pth',map_location='cpu',weights_only=False);model.load_state_dict(d['state_dict']);opt.load_state_dict(d['optimizer']);scheduler.load_state_dict(d['scheduler']);start=d['epoch']+1;step=d['global_step'];best=d['best_dev_accuracy'];active_stage=d['active_stage'];history=d['teacher_history'];boundaries=d['boundary_hashes'];exposures=d['exposures']
        if d['teacher_state_dict'] is not None:
            teacher=frozen_copy(model);teacher.load_state_dict(d['teacher_state_dict']);teacher_hash=d['teacher_hash'];hook=teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
        torch.set_rng_state(d['rng_torch']);torch.cuda.set_rng_state_all(d['rng_cuda']);random.setstate(d['rng_python']);np.random.set_state(d['rng_numpy'])
    log=(out/'events.jsonl').open('a',buffering=1)
    def emit(r):log.write(json.dumps(r)+'\n');print(json.dumps(r),flush=True)
    for epoch in range(start,epochs+1):
        stage=phase(epoch)
        if stage!=active_stage:
            if teacher is not None:assert digest(teacher)==teacher_hash and all(p.grad is None for p in teacher.parameters())
            if a.method!='C-Sup' and (teacher is None or a.method=='C-RelayKD'):
                if hook is not None:hook.remove()
                cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all();teacher=frozen_copy(model);teacher_hash=digest(teacher)
                assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(x,y) for x,y in zip(gpu_rng,torch.cuda.get_rng_state_all()))
                hook=teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
            history.append({'stage':stage,'created_at_step':step,'student_input_level':3 if a.direct else stage,'teacher_input_level':0 if a.direct and teacher is not None else guidance_level(a.method,stage),'teacher_state_sha256':teacher_hash,'source':'fixed initial' if a.method=='C-FixedKD' else 'student fixed previous-stage Last' if a.method=='C-RelayKD' else 'none'})
            emit({'event':'phase','epoch':epoch,'step':step,**history[-1]});active_stage=stage
        generator=torch.Generator().manual_seed(a.seed+epoch);sample_rng=torch.Generator(device='cuda').manual_seed(a.seed+epoch)
        loader=DataLoader(train,batch_size=128,shuffle=True,generator=generator,num_workers=4,persistent_workers=True);model.train();beg=time.monotonic()
        for index,b in enumerate(loader):
            hr,lr=b['hr'].cuda(),b['lr'].cuda();x=domain(hr,lr,3 if a.direct else stage);labels,lengths=encode(b['train_label'],decode.character,'cuda');opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
            supervised=ctc(logits,labels,lengths).mean();distill=supervised.new_zeros(())
            if teacher is not None:
                level=0 if a.direct else guidance_level(a.method,stage)
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(domain(hr,lr,level))
                distill=sequence_kd(logits,cache.pop('logits'),4,sample_rng)
            weight=min(1,(step+1)/130);loss=supervised+weight*distill
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite staged loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step();scheduler.step();step+=1;exposures+=len(x)
            if step%10==0 or a.smoke_steps:emit({'event':'train','epoch':epoch,'step':step,'stage':stage,'loss':float(loss.detach()),'ctc_loss':float(supervised.detach()),'kd_loss':float(distill.detach()),'lr':opt.param_groups[0]['lr'],'grad_norm':float(norm),'student_level':3 if a.direct else stage,'teacher_level':0 if a.direct and teacher is not None else guidance_level(a.method,stage)})
            if a.smoke_steps and index+1>=a.smoke_steps:break
        metric=validate(model,decode,dev,'lr',compute_cer=True);improved=metric['accuracy']>best;best=max(best,metric['accuracy']);emit({'event':'validation','epoch':epoch,'step':step,'metrics':metric,'epoch_seconds':time.monotonic()-beg})
        if epoch in [10,20,30]:
            boundaries[str(epoch)]=digest(model)
            if teacher is not None:assert digest(teacher)==teacher_hash and all(p.grad is None for p in teacher.parameters())
        payload={'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'global_step':step,'best_dev_accuracy':best,'config':config,'teacher_state_dict':teacher.state_dict() if teacher is not None else None,'teacher_hash':teacher_hash,'teacher_history':history,'active_stage':active_stage,'boundary_hashes':boundaries,'exposures':exposures,'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
    if teacher is not None:assert digest(teacher)==teacher_hash and all(p.grad is None for p in teacher.parameters())
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    if not a.smoke_steps:assert step==3900 and exposures==495660 and all(int(v['step'])==3900 for v in opt.state.values())
    result={'method':a.method,'seed':a.seed,'epochs':epochs,'global_step':step,'smoke':bool(a.smoke_steps),'student_initial_sha256':initial,'student_updated':digest(model)!=initial,'exposures':exposures,'teacher_unchanged_within_each_stage':True,'teacher_history':history,'boundary_hashes':boundaries,'parameters':sum(p.numel() for p in model.parameters()),'inference':'original Tiny LR greedy CTC'}
    (out/'completed.json').write_text(json.dumps(result,indent=2)+'\n');log.close()
if __name__=='__main__':main()
