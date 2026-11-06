"""Frozen E3-B trainer fork; only replace student inputs with HR/MR/LR stages."""
import argparse,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.stagewise_e3b import stagewise_input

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
def sequence_kd(student,teacher,samples,generator,reduction='mean'):
    # Monte Carlo cross entropy over CTC transcript distributions; no frame alignment.
    b,t,c=teacher.shape
    with torch.no_grad():
        paths=torch.multinomial(teacher.float().softmax(-1).reshape(-1,c),samples,replacement=True,generator=generator).reshape(b,t,samples).permute(0,2,1).reshape(b*samples,t)
        keep=(paths!=0);keep[:,1:]&=paths[:,1:]!=paths[:,:-1]
        lengths=keep.sum(1);targets=torch.zeros_like(paths)
        targets.scatter_add_(1,(keep.long().cumsum(1)-1).clamp_min(0),paths*keep)
    logits=student.repeat_interleave(samples,0)
    per_image=ctc(logits,targets,lengths).reshape(b,samples).mean(1)
    if reduction=='none':return per_image
    if reduction!='mean':raise ValueError(reduction)
    return per_image.mean()
@torch.inference_mode()
def validate(model,decode,loader,view,compute_cer=False):
    model.eval();n=correct=0;errors=characters=0
    for batch in loader:
        preds=decode_logits(model(batch[view].cuda()),decode.character)
        correct+=sum(normalize(p)==normalize(g) for p,g in zip(preds,batch['word']));n+=len(preds)
        if compute_cer:
            from rapidfuzz.distance import Levenshtein
            for pred,gt in zip(preds,batch['word']):
                pred,gt=normalize(pred),normalize(gt);errors+=Levenshtein.distance(pred,gt);characters+=len(gt)
    return {'accuracy':correct/n,'samples':n,**({'cer':errors/max(1,characters),'character_errors':errors,'characters':characters} if compute_cer else {})}
def main():
    p=argparse.ArgumentParser();p.add_argument('--direct',action='store_true');p.add_argument('--name',required=True);p.add_argument('--view',choices=['hr','lr'],default='lr');p.add_argument('--teacher');p.add_argument('--epochs',type=int,default=30);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--kd-weight',type=float,default=1.);p.add_argument('--samples',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--weight-mode',choices=['none','correct','confidence'],default='none');p.add_argument('--initial-predictions');p.add_argument('--output',required=True);p.add_argument('--smoke-steps',type=int,default=0);a=p.parse_args()
    if a.weight_mode!='none' and not a.teacher:raise ValueError('Reliability weighting requires a teacher')
    if a.weight_mode!='none' and not a.initial_predictions:raise ValueError('Record initial student correctness before E3')
    initial_cases={}
    if a.initial_predictions:
        initial_cases={r['sample_id']:r for r in [json.loads(line) for line in (ROOT/a.initial_predictions).open()]}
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
    config=vars(a)|{'method':'E6-Stagewise','course':'directLR diagnostic' if a.direct else 'HR10 -> MR6x24 down/up10 -> actualLR10; fixed original HR teacher','student_initial_sha256':initial,'teacher_state_sha256':teacher_hash,'input_protocol':'RGB bicubic 32x128 [-1,1]','seed':a.seed,'train_samples':len(train),'dev_samples':len(dev.dataset),'KD':'MC CTC transcript cross entropy, temperature=1; no frame KL','selection':'best on training-only dev; last at fixed budget'}
    if (out/'config.json').exists() and not a.smoke_steps:
        previous=json.loads((out/'config.json').read_text())
        for key in ['view','teacher','epochs','batch_size','lr','kd_weight','samples','seed','student_initial_sha256','teacher_state_sha256','weight_mode','initial_predictions','direct']:
            if previous.get(key,{'weight_mode':'none','initial_predictions':None}.get(key))!=config[key]:raise ValueError(f'Resume configuration changed: {key}')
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
        model.train();beg=time.monotonic();reliability_totals={k:0. for k in ['samples','teacher_correct','gated','gated_initial_student_correct','weight_sum','weight_square_sum','raw_kd_sum','weighted_kd_sum','empty_weight_batches']}
        for index,batch in enumerate(loader):
            x=batch[a.view].cuda() if a.direct else stagewise_input(batch['hr'].cuda(),batch['lr'].cuda(),epoch);labels,lengths=encode(batch['train_label'],decode.character,'cuda');optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x)
            supervised=ctc(logits,labels,lengths).mean();distill=supervised.new_zeros(());extra={}
            if teacher is not None:
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(batch['hr'].cuda())
                teacher_logits=cache.pop('logits')
                if a.weight_mode=='none':distill=sequence_kd(logits,teacher_logits,a.samples,sample_rng)
                else:
                    from reproduction.textzoom.reliability import reliability,weighted_mean
                    values=sequence_kd(logits,teacher_logits,a.samples,sample_rng,reduction='none')
                    weights,correct=reliability(teacher_logits,batch['word'],decode.character,a.weight_mode)
                    distill=weighted_mean(values,weights)
                    initial_correct=weights.new_tensor([initial_cases[key]['initial_student_correct'] for key in batch['id']])
                    gated=weights==0;count=len(weights);weight_sum=float(weights.sum());weight_square_sum=float(weights.square().sum())
                    increments={'samples':count,'teacher_correct':float(correct.sum()),'gated':int(gated.sum()),'gated_initial_student_correct':float(initial_correct[gated].sum()),'weight_sum':weight_sum,'weight_square_sum':weight_square_sum,'raw_kd_sum':float(values.detach().sum()),'weighted_kd_sum':float(distill.detach())*count,'empty_weight_batches':int(weight_sum==0)}
                    for key,value in increments.items():reliability_totals[key]+=value
                    extra={'raw_kd_loss':float(values.detach().mean()),'kd_weight_mean':weight_sum/count,'teacher_correct_fraction':float(correct.mean()),'gated_fraction':float(gated.float().mean()),'effective_sample_fraction':weight_sum**2/max(count*weight_square_sum,1e-12)}
            weight=a.kd_weight*min(1,(step+1)/batches);loss=supervised+weight*distill
            if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite loss step {step}')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step();scheduler.step();step+=1
            if step%10==0 or a.smoke_steps:emit({'event':'train','step':step,'epoch':epoch,'loss':float(loss),'ctc_loss':float(supervised),'kd_loss':float(distill),'lr':optimizer.param_groups[0]['lr'],'grad_norm':float(norm),**extra})
            if a.smoke_steps and index+1>=a.smoke_steps:break
        if a.weight_mode!='none':
            totals=reliability_totals;count=totals['samples']
            emit({'event':'reliability','epoch':epoch,'step':step,**totals,'teacher_correct_fraction':totals['teacher_correct']/count,'gated_fraction':totals['gated']/count,'initial_student_correct_among_gated':totals['gated_initial_student_correct']/totals['gated'] if totals['gated'] else None,'mean_sample_weight':totals['weight_sum']/count,'effective_sample_fraction':totals['weight_sum']**2/max(count*totals['weight_square_sum'],1e-12),'raw_kd_loss_snapshot_free_mean':totals['raw_kd_sum']/count,'weighted_kd_loss_batch_size_weighted_mean':totals['weighted_kd_sum']/count})
        metric=validate(model,decode,dev,a.view,compute_cer=a.weight_mode!='none');improved=metric['accuracy']>best;best=max(best,metric['accuracy']);emit({'event':'validation','step':step,'epoch':epoch,'metrics':metric,'epoch_seconds':time.monotonic()-beg})
        payload={'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch,'global_step':step,'best_dev_accuracy':best,'config':config,'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state()}
        for path in ([out/'last.pth',out/'best.pth'] if improved else [out/'last.pth']):
            temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)
    if teacher is not None and (digest(teacher)!=teacher_hash or any(p.grad is not None for p in teacher.parameters())):raise AssertionError('teacher changed')
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):raise FloatingPointError('nonfinite final model')
    final={'name':a.name,'epochs':a.epochs,'global_step':step,'smoke':bool(a.smoke_steps),'student_initial_sha256':initial,'teacher_unchanged':teacher is not None,'best_dev_accuracy':best,'checkpoint':str(out/'last.pth')}
    (out/'completed.json').write_text(json.dumps(final,indent=2)+'\n');log.close()
if __name__=='__main__':main()
