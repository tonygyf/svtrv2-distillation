"""One GPU, one frozen DLRG candidate; dry-run gates precede 30-epoch training."""
import fcntl,json,statistics,subprocess,sys,time
from pathlib import Path
import torch
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.train import digest
from reproduction.textzoom.dlrg import character_loss
from reproduction.textzoom.reliability import sequence_confidence
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.e3_pilot import save,read,sha

OUT=ROOT/'reproduction/results/textzoom/dlrg'
RUN=ROOT/'reproduction/runs/textzoom-dlrg/DLRG-v1-seed42'
DIAG=ROOT/'reproduction/runs/textzoom-dlrg/diagnostics'
CACHE=ROOT/'reproduction/runs/textzoom-e3/diagnostics/train-reliability.jsonl'
TEACHER=ROOT/'weights/tiny/best.pth'


def command(module,folder,character_weight=None,smoke=False):
    args=[sys.executable,'-u','-m',module,'--name',folder.name,'--seed','42','--epochs','1' if smoke else '30','--teacher',str(TEACHER),'--weight-mode','confidence','--initial-predictions',str(CACHE),'--output',str(folder)]
    if character_weight is not None:args+=['--character-weight',str(character_weight)]
    if smoke:args+=['--smoke-steps','3']
    with (ROOT/'logs'/f'{folder.name}.log').open('a') as stream:
        subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def dry_run():
    baseline=DIAG/'E3B-baseline';disabled=DIAG/'DLRG-character-off';enabled=DIAG/'DLRG-character-on'
    for folder,module,weight in [(baseline,'reproduction.textzoom.train',None),(disabled,'reproduction.textzoom.train_dlrg',0),(enabled,'reproduction.textzoom.train_dlrg',1)]:
        if not (folder/'completed.json').exists():command(module,folder,weight,True)
    base=torch.load(baseline/'last.pth',map_location='cpu',weights_only=False)['state_dict']
    off=torch.load(disabled/'last.pth',map_location='cpu',weights_only=False)['state_dict']
    maximum=max(float((base[k]-off[k]).abs().max()) for k in base)
    assert maximum==0, f'Character-off baseline regression: {maximum}'
    assert read(enabled/'completed.json')['teacher_unchanged']
    seed_everything(42)
    student,_,_=ctc_model('tiny',TEACHER);student=student.cuda().train()
    teacher,_,_=ctc_model('tiny',TEACHER);teacher=teacher.cuda().eval().requires_grad_(False)
    teacher_before=digest(teacher);student_before=digest(student);cache={}
    hook=teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
    rows=[Pairs('train')[i] for i in range(8)]
    with torch.autocast('cuda',dtype=torch.bfloat16):sl=student(torch.stack([r['lr'] for r in rows]).cuda())
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):teacher(torch.stack([r['hr'] for r in rows]).cuda())
    tl=cache['logits'];loss,stats=character_loss(sl,tl,sequence_confidence(tl));loss.backward()
    norms={name:sum(float(p.grad.float().square().sum()) for p in module.parameters() if p.grad is not None)**.5 for name,module in [('encoder',student.encoder),('decoder',student.decoder)]}
    assert all(value>0 and torch.isfinite(torch.tensor(value)) for value in norms.values())
    torch.nn.utils.clip_grad_norm_(student.parameters(),5,error_if_nonfinite=True)
    torch.optim.AdamW(student.parameters(),lr=1e-4,weight_decay=.05).step()
    assert digest(student)!=student_before
    assert digest(teacher)==teacher_before and all(p.grad is None for p in teacher.parameters())
    hook.remove()
    result={'status':'passed','baseline_character_off_max_parameter_difference':maximum,'baseline_equivalence_steps':3,'enabled_dry_steps':3,'teacher_unchanged':True,'character_only_student_updated':True,'character_only_loss':float(loss.detach()),'character_only_gradient_norms':norms,**{k:float(v) for k,v in stats.items()}}
    save(OUT/'dry-run.json',result)
    del student,teacher,base,off,loss,sl,tl;torch.cuda.empty_cache()
    return result


def summarize():
    done=read(RUN/'completed.json');assert done['global_step']==3900 and done['epochs']==30 and not done['smoke'] and done['teacher_unchanged']
    cfg=read(RUN/'config.json')
    assert cfg['student_initial_sha256']==read(ROOT/'reproduction/runs/textzoom-e3/E3-B/config.json')['student_initial_sha256']
    events=[json.loads(line) for line in (RUN/'events.jsonl').read_text().splitlines()]
    validations=[r for r in events if r['event']=='validation'];assert [r['epoch'] for r in validations]==list(range(1,31))
    best=max(validations,key=lambda r:r['metrics']['accuracy'])
    run={'code':'DLRG-v1','seed':42,'best_epoch':best['epoch'],'validation':validations}
    for kind in ['last','best']:
        checkpoint=RUN/(kind+'.pth');path=OUT/f'DLRG-v1-seed42-{kind}.json'
        model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval()
        pred=OUT/f'DLRG-v1-seed42-{kind}-dev-predictions.jsonl'
        row=evaluate(model,decode,'dev','lr',pred)
        expected=validations[-1 if kind=='last' else best['epoch']-1]['metrics']
        assert row['accuracy']==expected['accuracy'] and row['cer']==expected['cer']
        save(path,{'experiment':f'DLRG-v1 · seed42 · 开发验证','research_family':'DLRG-KD','seed':42,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':cfg['input_protocol'],'normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]})
        run[kind+'_accuracy_percent']=100*row['accuracy'];run[kind+'_cer_percent']=100*row['cer']
        del model;torch.cuda.empty_cache()
    run['last5_accuracy_percent']=100*statistics.mean(r['metrics']['accuracy'] for r in validations[-5:])
    run['last5_cer_percent']=100*statistics.mean(r['metrics']['cer'] for r in validations[-5:])
    controls=read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json')['runs']
    paired=[{k:r[k] for k in ['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent','last5_accuracy_percent','last5_cer_percent','best_epoch']} for r in controls if r['seed']==42 and r['code'] in ['E1','E2','E3-B']]
    paired.append({k:v for k,v in run.items() if k!='validation'})
    save(OUT/'summary.json',{'status':'complete','stage':'development_only','test_evaluated':False,'seed':42,'comparison':paired,'run':run,'teacher_unchanged':True,'primary':'fixed-budget Last CER; single candidate, single seed, exploratory'})


def main():
    OUT.mkdir(parents=True,exist_ok=True);DIAG.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pilot=read(ROOT/'reproduction/results/textzoom/e3/locked-pilot.json')
        assert all(sha(ROOT/name)==value for name,value in pilot['source_sha256'].items())
        protocol={'algorithm':'DLRG-KD v1','status':'candidate; efficacy and novelty unproven','seed':42,'epochs':30,'steps':3900,'batch_size':128,'lr':1e-4,'weight_decay':.05,'precision':'bf16 train / fp32 dev','sample_lambda':1.,'character_lambda':1.,'warmup':'both KD coefficients linear over first 130 steps','sample_loss':'unchanged E3-B K=4 temperature=1 MC CTC transcript CE; sequence-confidence self-normalized weighted mean','sample_reliability':'exp(log P_CTC(teacher greedy raw transcript | HR) / max(transcript length,1)); detached','character_transcript':'teacher greedy raw 94-character alphabet; no ground truth used in reliability or character alignment','alignment':'separate teacher/student exact forward-backward CTC posterior over blank-interleaved occurrence states; detached posterior; each tensor uses its own time axis','character_distribution':'per occurrence posterior-weighted time average of frame softmax across all 95 classes','character_reliability':'teacher pooled probability assigned to its transcript character; detached; heuristic, not calibrated correctness','character_loss':'within-image reliability-normalized KL(q_teacher || q_student), then sequence-confidence-normalized across valid images','blank':'exclude blank temporal states, retain blank class in character distributions; no extra blank loss','empty_or_infeasible':'skip character KD only; keep supervised CTC and sample KD','supervision':'all 16522 train samples use real-label CTC; frozen original official Tiny teacher; full-parameter Tiny student','selection':'earliest maximum dev word accuracy for Best; fixed budget Last primary CER; no test inference','development_samples':837,'source_sha256':{name:sha(ROOT/name) for name in ['reproduction/textzoom/dlrg.py','reproduction/textzoom/train_dlrg.py','reproduction/textzoom/train.py','reproduction/textzoom/reliability.py','reproduction/tests/test_dlrg.py','reproduction/textzoom/run_dlrg.py']},'teacher_checkpoint_sha256':sha(TEACHER),'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),'ablations':'--kd-weight 0; --character-weight 0; --uniform-character-weights; switches prepared, no additional training scheduled'}
        protocol_path=OUT/'locked-protocol.json'
        if protocol_path.exists():assert read(protocol_path)==protocol,'Candidate code/config changed after protocol freeze'
        else:save(protocol_path,protocol)
        save(OUT/'status.json',{'status':'dry_run','started_unix':time.time(),'host_gpu':1,'docker_gpu':0})
        if not (OUT/'dry-run.json').exists():dry_run()
        save(OUT/'status.json',{'status':'training','host_gpu':1,'docker_gpu':0})
        if not (RUN/'completed.json').exists():command('reproduction.textzoom.train_dlrg',RUN,1)
        summarize()
        save(OUT/'status.json',{'status':'complete','host_gpu':1,'docker_gpu':0,'test_evaluated':False})
        print('COMPLETE DLRG v1 seed42 development experiment',flush=True)

if __name__=='__main__':main()
