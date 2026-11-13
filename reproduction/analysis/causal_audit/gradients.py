"""Fixed checkpoint diagnostics: autograd only, no optimizer construction/update."""
import collections,fcntl,gc,json,time
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from rapidfuzz.distance import Levenshtein
from reproduction.analysis.causal_audit.common import ROOT,OUT,read,save,export,sha,protocol
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,collate
from reproduction.textzoom.domain_transfer.train import supervised_loss
from reproduction.common import ctc_model
from reproduction.textzoom.train import digest,sequence_kd
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.drop_path.consistency_loss import symmetric_kl
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.data import normalize
from reproduction.textzoom.order_controls.run import GPUS,gpu_state

SETTINGS=[('Order-Reverse','textzoom-order','base','virtual KD'),
          ('KD-Reverse-Base','textzoom-base-curriculum','base','trained KD'),
          ('KD-Reverse-Tiny','textzoom-base-curriculum','tiny','trained KD'),
          ('Domain-L','textzoom-domain',None,'virtual consistency'),
          ('Consistency-DualLR','textzoom-drop-path',None,'trained consistency')]


def cosine(a,b):
    norm=a.norm()*b.norm()
    return float(torch.dot(a.flatten(),b.flatten())/norm) if norm>1e-20 else None


def vector(grads,params):
    return torch.cat([(g.detach().float() if g is not None else torch.zeros_like(p,dtype=torch.float32)).flatten() for g,p in zip(grads,params)])


def diagnose(code,parent,size,meaning,seed,p):
    path=ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}/last.pth';original_sha=sha(path)
    model,objective,decoder,cfg=official_components();payload=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(payload['state_dict'],strict=True);del payload
    model=model.cuda().train();initial=digest(model);named=list(model.named_parameters());params=[x[1] for x in named]
    teacher=None;cache={}
    if size:
        teacher,_,_=ctc_model(size,ROOT/f'weights/{size}/best.pth');teacher=teacher.cuda().eval().requires_grad_(False)
        thash=digest(teacher);handle=teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
    data=OfficialPairs('train',seed=seed);data.epoch=1
    index={f'{split}/{row["index"]:09d}':i for i,(split,row) in enumerate(data.items)}
    subset=Subset(data,[index[k] for k in p['gradient']['training_ids']])
    groups=next(iter(DataLoader(subset,batch_size=128,num_workers=0,collate_fn=collate)))
    n=sum(len(g['id']) for g in groups);tokens=sum(int((g['labels'][3]+g['labels'][6]).sum()) for g in groups);assert n==128
    result=[];layers=[];samples=[];audits=[]
    for repeat in range(2):
        buffers=[(v,v.clone()) for v in model.buffers()]
        torch.manual_seed(20261114+seed+repeat*1000);torch.cuda.manual_seed_all(20261114+seed+repeat*1000)
        rng=torch.Generator(device='cuda').manual_seed(20261114+seed+repeat*1000)
        prepared=[];denominator=0.
        with torch.no_grad():
            for g in groups:
                raw=w=None
                if teacher is not None:
                    with torch.autocast('cuda',dtype=torch.bfloat16):teacher(g['hr'].cuda())
                    raw=cache.pop('logits');w,_=reliability(raw,g['word'],decoder.character,'confidence');denominator+=float(w.sum())
                prepared.append((g,raw,w))
        all_sup=[];all_ctc=[];all_main=[];all_kd=[];logits=[];metadata=[]
        for g,raw,w in prepared:
            x=g['lr'].cuda();hr=g['hr'].cuda();labels=[t.cuda() for t in g['labels']]
            a,sup,ctc,_=supervised_loss(model,objective,cfg,x,labels,n,tokens)
            b,aux,auxctc,_=supervised_loss(model,objective,cfg,hr if size else x,labels,n,tokens)
            la,lb=a['ctc_pred'],b['ctc_pred'];logits.append(la)
            if size:
                terms=sequence_kd(la,raw,4,rng,reduction='none');kd=(terms*w).sum()/max(denominator,1e-12)
                teacher_words=decode_logits(raw,decoder.character)
            else:
                weight=read(ROOT/'reproduction/results/textzoom/drop-path-factorial/consistency-calibration.json')['weight']
                kd=weight*symmetric_kl(la,lb).sum()/n;teacher_words=[None]*len(x)
            all_sup.append(.5*(sup+aux));all_ctc.append(.05*(ctc+auxctc));all_main.append(ctc);all_kd.append(kd)
            metadata.append((g,teacher_words,la.detach(),x.shape))
        loss_c=sum(all_ctc);loss_s=sum(all_sup);loss_k=sum(all_kd);loss_main=sum(all_main)
        main_g=torch.autograd.grad(loss_main,logits,retain_graph=True)
        kd_g=torch.autograd.grad(loss_k,logits,retain_graph=True)
        for (g,teacher_words,raw,shape),ga,gb in zip(metadata,main_g,kd_g):
            words=decode_logits(raw,decoder.character)
            for i,(key,gt,pred,tw) in enumerate(zip(g['id'],g['word'],words,teacher_words)):
                ca=ga[i].detach().float();kb=gb[i].detach().float()
                samples.append(dict(code=code,meaning=meaning,seed=seed,repeat=repeat,sample_id=key,
                    teacher_correct=(normalize(tw)==normalize(gt)) if tw is not None else None,
                    student_correct=normalize(pred)==normalize(gt),student_edits=Levenshtein.distance(normalize(gt),normalize(pred)),
                    ctc_main_logit_grad_norm=float(ca.norm()),kd_main_logit_grad_norm=float(kb.norm()),
                    logit_cosine=cosine(ca,kb),ctc_blank_grad_mean=float(ca[:,0].mean()),kd_blank_grad_mean=float(kb[:,0].mean()),
                    kd_blank_negative_fraction=float((kb[:,0]<0).float().mean()),
                    grad_scope='Per-image main-logit gradient; not per-image encoder parameter gradient; consistency also has auxiliary-logit gradient.'))
        gc_=torch.autograd.grad(loss_c,params,retain_graph=True,allow_unused=True)
        gs_=torch.autograd.grad(loss_s,params,retain_graph=True,allow_unused=True)
        gk_=torch.autograd.grad(loss_k,params,allow_unused=True)
        vc,vs,vk=[vector(g,params) for g in [gc_,gs_,gk_]]
        result.append(dict(code=code,meaning=meaning,teacher=size,seed=seed,repeat=repeat,
            ctc_loss=float(loss_c.detach()),supervised_loss=float(loss_s.detach()),kd_loss=float(loss_k.detach()),
            ctc_grad_norm=float(vc.norm()),supervised_grad_norm=float(vs.norm()),kd_grad_norm=float(vk.norm()),
            kd_ctc_cosine=cosine(vk,vc),kd_supervised_cosine=cosine(vk,vs),
            parameter_scope='Full trainable Tiny including SGM; unused CTC/KD SGM-only gradients set to0.',
            actual_step_scope='Endpoint model, phase30 Reverse HR auxiliary or same LR auxiliary;128fixed train images with epoch1augmentation.'))
        grouped=collections.defaultdict(lambda:[[],[],[]])
        for (param_name,param),cg,sg,kg in zip(named,gc_,gs_,gk_):
            layer='.'.join(param_name.split('.')[:3])
            for idx,grad in enumerate([cg,sg,kg]):grouped[layer][idx].append((grad.detach().float() if grad is not None else torch.zeros_like(param,dtype=torch.float32)).flatten())
            if param_name in ['decoder.ctc_decoder.fc.weight','decoder.ctc_decoder.fc.bias']:
                for label,sl in [('blank',slice(0,1)),('nonblank',slice(1,None))]:
                    av=(cg.detach().float() if cg is not None else torch.zeros_like(param))[sl].flatten()
                    bv=(kg.detach().float() if kg is not None else torch.zeros_like(param))[sl].flatten()
                    layers.append(dict(code=code,seed=seed,repeat=repeat,layer=param_name+':'+label,
                        ctc_norm=float(av.norm()),kd_norm=float(bv.norm()),ctc_rms=float(av.square().mean().sqrt()),
                        kd_rms=float(bv.square().mean().sqrt()),cosine=cosine(av,bv)))
        for layer,(c,s,k) in grouped.items():
            a,b=torch.cat(c),torch.cat(k)
            layers.append(dict(code=code,seed=seed,repeat=repeat,layer=layer,ctc_norm=float(a.norm()),kd_norm=float(b.norm()),
                ctc_rms=float(a.square().mean().sqrt()),kd_rms=float(b.square().mean().sqrt()),cosine=cosine(a,b)))
        with torch.no_grad():
            for value,original in buffers:value.copy_(original)
        assert digest(model)==initial and all(v.grad is None for v in model.parameters())
        audits.append(dict(repeat=repeat,student_state_restored=True,no_parameter_grads_accumulated=True,no_optimizer_created=True))
        del vc,vs,vk,gc_,gs_,gk_,prepared,metadata,logits,all_sup,all_ctc,all_main,all_kd,main_g,kd_g,loss_c,loss_s,loss_k,loss_main
        gc.collect();torch.cuda.empty_cache()
    if teacher is not None:
        assert digest(teacher)==thash and all(v.grad is None for v in teacher.parameters());handle.remove()
    assert sha(path)==original_sha
    save(f'gradient-jobs/{code}-seed{seed}.json',dict(status='complete',checkpoint_sha256=original_sha,
        summary=result,layers=layers,samples=samples,audits=audits,teacher_frozen=True if teacher else None,
        no_optimizer_update=True,source_sha256=sha(__file__)))
    del model,teacher;gc.collect();torch.cuda.empty_cache()


def main():
    p=protocol();torch.set_num_threads(2)
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);state=gpu_state(GPUS[0])
        assert not state['processes'] and state['memory_mib']<1024 and state['utilization_percent']<5
        save('gradient-gpu-check.json',state)
        total=len(SETTINGS)*3;done=0
        for code,parent,size,meaning in SETTINGS:
            for seed in [42,43,44]:
                target=OUT/f'gradient-jobs/{code}-seed{seed}.json'
                save('gradient-progress.json',dict(status='diagnostic',completed=done,total=total,current=f'{code} seed{seed}',no_training=True))
                if not target.exists():diagnose(code,parent,size,meaning,seed,p)
                else:assert read(target)['source_sha256']==sha(__file__)
                done+=1;print('GRADIENT_NO_UPDATE',code,seed,flush=True)
        jobs=[read(p) for p in sorted((OUT/'gradient-jobs').glob('*.json'))]
        for key,filename in [('summary','gradient-parameters.csv'),('layers','gradient-layers.csv'),('samples','gradient-logits-per-image.csv')]:
            export(filename,[r for job in jobs for r in job[key]])
        save('gradient-results.json',dict(status='complete',jobs=15,rows=[r for j in jobs for r in j['summary']],
            no_optimizer_updates=True,checkpoints_unchanged=True,student_buffers_restored=True,
            limitation='Fixed endpoint/two stochastic draws, not longitudinal gradients or controlled training mediation.'))
        save('gradient-progress.json',dict(status='complete',completed=done,total=total,no_training=True))
        save('gradient-gpu-release.json',gpu_state(GPUS[0]))


if __name__=='__main__':main()
