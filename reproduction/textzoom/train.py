"""Matched-budget LR fine-tuning and HR->LR CTC sequence distillation."""
import argparse,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.evaluate import decode_logits

def digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def encode(words,chars,device):
    ids={c:i for i,c in enumerate(chars)};seqs=[[ids[c] for c in w] for w in words]
    lengths=torch.tensor([len(s) for s in seqs],dtype=torch.long,device=device)
    target=torch.zeros(len(seqs),max(1,max(map(len,seqs))),dtype=torch.long,device=device)
    for i,s in enumerate(seqs):target[i,:len(s)]=torch.tensor(s,device=device)
    return target,lengths
def ctc(logits,labels,lengths):
    steps=torch.full((logits.shape[0],),logits.shape[1],dtype=torch.long,device=logits.device)
    return F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),labels,steps,lengths,blank=0,reduction='none',zero_infinity=True)/lengths.clamp_min(1)
def sequence_kd(student,teacher,samples,generator):
    # Monte Carlo cross entropy over CTC transcript distributions; no frame alignment.
    b,t,c=teacher.shape
    with torch.no_grad():
        paths=torch.multinomial(teacher.float().softmax(-1).reshape(-1,c),samples,replacement=True,generator=generator).reshape(b,t,samples).permute(0,2,1).reshape(b*samples,t)
        keep=(paths!=0);keep[:,1:]&=paths[:,1:]!=paths[:,:-1]
        lengths=keep.sum(1);targets=torch.zeros_like(paths)
        targets.scatter_add_(1,(keep.long().cumsum(1)-1).clamp_min(0),paths*keep)
    logits=student.repeat_interleave(samples,0)
    return ctc(logits,targets,lengths).reshape(b,samples).mean(1).mean()
@torch.inference_mode()
def validate(model,decode,loader,view):
    model.eval();n=correct=0
    for batch in loader:
        preds=decode_logits(model(batch[view].cuda()),decode.character)
        correct+=sum(normalize(p)==normalize(g) for p,g in zip(preds,batch['word']));n+=len(preds)
    return {'accuracy':correct/n,'samples':n}
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--view',choices=['hr','lr'],default='lr');p.add_argument('--teacher');p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--kd-weight',type=float,default=1.);p.add_argument('--samples',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);a=p.parse_args()
    if a.teacher and a.view!='lr':raise ValueError('Cross-quality student must receive LR')
    seed_everything(a.seed);out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    model,cfg,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda();initial=digest(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.05)
    train=Pairs('train');dev=DataLoader(Pairs('dev'),batch_size=128,num_workers=4,shuffle=False)
    batches=math.ceil(len(train)/a.batch_size);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs*batches)
    teacher=None;cache={};teacher_hash=None
    # Teacher construction must not change the student's dropout RNG stream.
    student_rng=torch.get_rng_state();student_cuda_rng=torch.cuda.get_rng_state_all()
    if a.teacher:
        teacher,_,_=ctc_model('tiny',ROOT/a.teacher);teacher=teacher.cuda().eval().requires_grad_(False);teacher_hash=digest(teacher)
        teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.__setitem__('logits',o.detach()))
        torch.set_rng_state(student_rng);torch.cuda.set_rng_state_all(student_cuda_rng)
    config=vars(a)|{'student_initial_sha256':initial,'teacher_state_sha256':teacher_hash,'input_protocol':'RGB bicubic 32x128 [-1,1]','seed':a.seed,'train_samples':len(train),'dev_samples':len(dev.dataset),'KD':'MC CTC transcript cross entropy, temperature=1; no frame KL','selection':'best on training-only dev; last at fixed budget'}
    if (out/'config.json').exists() and not a.smoke_steps:
        previous=json.loads((out/'config.json').read_text())
        for key in ['view','teacher','epochs','batch_size','lr','kd_weight','samples','seed','student_initial_sha256','teacher_state_sha256']:
            if previous[key]!=config[key]:raise ValueError(f'Resume configuration changed: {key}')
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    start=1;step=0;best=-1
    latest=out/'last.pth'
    if latest.exists() and not a.smoke_steps:
        state=torch.load(latest,map_location='cpu',weights_only=False);model.load_state_dict(state['state_dict'],strict=True);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);start=state['epoch']+1;step=state['global_step'];best=state['best_dev_accuracy'];torch.set_rng_state(state['rng_torch']);torch.cuda.set_rng_state_all(state['rng_cuda']);random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy'])
    log=(out/'events.jsonl').open('a',buffering=1)
    def emit(x):log.write(json.dumps(x)+'\n');print(json.dumps(x),flush=True)
    for epoch in range(start,a.epochs+1):
        generator=torch.Generator().manual_seed(a.seed+epoch);sample_rng=torch.Generator(device='cuda').manual_seed(a.seed+epoch)
        loader=DataLoader(train,batch_size=a.batch_size,shuffle=True,generator=generator,num_workers=4,persistent_workers=True)
        model.train();beg=time.monotonic()
        for index,batch in enumerate(loader):
            x=batch[a.view].cuda();labels,lengths=encode(batch['train_label'],decode.character,'cuda');optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
            supervised=ctc(logits,labels,lengths).mean();distill=supervised.new_zeros(())
            if teacher is not None:
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(batch['hr'].cuda())
                distill=sequence_kd(logits,cache.pop('logits'),a.samples,sample_rng)
            weight=a.kd_weight*min(1,(step+1)/batches);loss=supervised+weight*distill
            if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss step {step}')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step();scheduler.step();step+=1
            if step%10==0 or a.smoke_steps:emit({'event':'train','step':step,'epoch':epoch,'loss':float(loss),'ctc_loss':float(supervised),'kd_loss':float(distill),'lr':optimizer.param_groups[0]['lr'],'grad_norm':float(norm)})
            if a.smoke_steps and index+1>=a.smoke_steps:break
        metric=validate(model,decode,dev,a.view);improved=metric['accuracy']>best;best=max(best,metric['accuracy']);emit({'event':'validation','step':step,'epoch':epoch,'metrics':metric,'epoch_seconds':time.monotonic()-beg})
        payload={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'global_step':step,'best_dev_accuracy':best,'config':config,'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
            temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)
    if teacher is not None and (digest(teacher)!=teacher_hash or any(p.grad is not None for p in teacher.parameters())):raise AssertionError('teacher changed')
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):raise FloatingPointError('nonfinite final model')
    final={'name':a.name,'epochs':a.epochs,'global_step':step,'smoke':bool(a.smoke_steps),'student_initial_sha256':initial,'teacher_unchanged':teacher is not None,'best_dev_accuracy':best,'checkpoint':str(out/'last.pth')}
    (out/'completed.json').write_text(json.dumps(final,indent=2)+'\n');log.close()
if __name__=='__main__':main()
