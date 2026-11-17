"""Three fixed Base->Tiny runs on idle GPUs; no test-based model selection."""
import fcntl
import json
import os
import subprocess
import sys
import time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.order_controls.run import GPUS, gpu_state
from reproduction.textzoom.kdltr.train import code_for

OUT=ROOT/'reproduction/results/textzoom/kdltr'
RUN=ROOT/'reproduction/runs/textzoom-kdltr'
SEEDS=[42,43,44]
CODE=code_for('reverse','base')


def folder(seed):
    return RUN/f'{CODE}-seed{seed}'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protocol.json').exists():
        protected={}
        for seed in SEEDS:
            for parent,code in [('textzoom-order','Order-Reverse'),('textzoom-base-curriculum','KD-Reverse-Base'),('textzoom-base-curriculum','KD-Reverse-Tiny')]:
                base=ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}'
                for name in ['last.pth','best.pth','config.json','completed.json','events.jsonl','last-dev-predictions.jsonl','best-dev-predictions.jsonl']:
                    path=base/name;protected[str(path.relative_to(ROOT))]=sha(path)
        for p in [ROOT/'weights/tiny/best.pth',ROOT/'weights/base/best.pth',ROOT/'weights/tiny/config.yml',ROOT/'weights/base/config.yml',ROOT/'reproduction/results/textzoom/data-audit.json',ROOT/'reproduction/results/textzoom/staged-aux/mr-calibration.json']:
            protected[str(p.relative_to(ROOT))]=sha(p)
        save(OUT/'protected.json',protected)
        files=list((ROOT/'reproduction/textzoom/kdltr').glob('*.py'))+[ROOT/'reproduction/tests/test_kdltr.py']+list((ROOT/'openrec').rglob('*.py'))
        save(OUT/'source-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(files)})
        save(OUT/'protocol.json',dict(registered_at=time.time(),method=CODE,seeds=SEEDS,epochs=30,steps=3900,
             teacher='frozen official Base HR',student='official Tiny; native MSR/SGM; unchanged LR-only inference',
             supervised='Reverse LR10->MR10->HR10 auxiliary; real LR main all30; .5/.5 losses; historical MR3/16',
             losses=dict(visual=.5,semantic=.00625,soft=5.,semantic_temperature=.1,soft_temperature=4,beam_topk=6,beam_width=3,alpha=.2,path_threshold=.1),
             origin='https://github.com/csguoh/KD-LTR',upstream_commit='2c2ddbb951a625e640dcc422a509347e02d955a7',
             classification='explicit SVTRv2/CTC adaptation, not unchanged original-method reproduction',
             adaptation='GT-conditioned CTC occurrence alignment independently for HR/LR; training-only projections; no blank-as-EOS; fixed character-length beam; local shape-microbatch contrastive negatives',
             weight_choice='Paper Sec4.2 CE4,visual2,semantic.025,soft20 normalized by4; author code has different mapping; no Dev calibration or search',
             primary='candidate vs Order-Reverse matched-seed fixedLast; secondary vs historical Reverse Base/Tiny K4 KD',
             success_rule=dict(cer_improvement_pp_at_least=.3,cer_improved_seeds_at_least=2,word_mean_no_decrease=True),
             selection='Last30 primary, dev-accuracy Best auxiliary; all outcomes reported; no early stopping or test inference',
             estr='fixedLast3 post-training scores on previously exposed ESTR60; reporting only, no tuning',max_parallel=2))
    guard()


def guard():
    for filename in ['source-lock.json','protected.json']:
        for name,digest in read(OUT/filename).items():
            assert sha(ROOT/name)==digest,'Preserved source/artifact changed: '+name


def status(state,active=None,error=None):
    active=active or {};jobs=[]
    for seed in SEEDS:
        target=folder(seed);last={}
        if (target/'events.jsonl').exists():
            for line in reversed((target/'events.jsonl').read_text().splitlines()):
                try:last=json.loads(line);break
                except json.JSONDecodeError:continue
        done=read(target/'completed.json') if (target/'completed.json').exists() else None
        jobs.append(dict(seed=seed,status='complete' if done else 'training' if seed in active else 'pending',gpu=active.get(seed),epoch=last.get('epoch',0),step=last.get('step',0),last=done['last'] if done else None))
    save(OUT/'progress.json',dict(status=state,jobs=jobs,error=error,updated=time.time()))


def audit(seed):
    done=read(folder(seed)/'completed.json');cfg=read(folder(seed)/'config.json')
    assert done['global_step']==3900 and done['epochs']==30 and not done['smoke']
    assert done['teacher_unchanged'] and done['student_updated'] and done['inference_parameters']==5128255
    ref=ROOT/f'reproduction/runs/textzoom-order/Order-Reverse-seed{seed}'
    assert cfg['student_initial_sha256']==read(ref/'config.json')['student_initial_sha256']
    def events(path,event):return [r for r in map(json.loads,(path/'events.jsonl').read_text().splitlines()) if r['event']==event]
    actual,old=events(folder(seed),'transfer_epoch'),events(ref,'transfer_epoch')
    assert len(actual)==len(old)==30
    for key in ['samples','sample_order_sha256','augmented_input_sha256','auxiliary_input_sha256','infeasible_ids']:
        assert [r[key] for r in actual]==[r[key] for r in old],key
    assert [r['lr'] for r in events(folder(seed),'train')]==[r['lr'] for r in events(ref,'train')]
    save(OUT/f'audit-seed{seed}.json',dict(status='passed',matched_order_inputs_auxiliary_lr=True,teacher_frozen=True,student_updated=True,inference_parameters=5128255))


def main():
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare();pending=[s for s in SEEDS if not (folder(s)/'completed.json').exists()];active={};checks=[]
        try:
            while pending or active:
                for seed,(process,log,gpu) in list(active.items()):
                    if process.poll() is None:continue
                    log.close();del active[seed]
                    if process.returncode:raise RuntimeError(f'seed{seed} failed; see logs/kdltr-seed{seed}.log')
                    audit(seed)
                for gpu in GPUS:
                    if not pending or gpu in [v[2] for v in active.values()]:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>=1024 or state['utilization_percent']>5:continue
                    seed=pending.pop(0);checks.append(state|dict(seed=seed));save(OUT/'gpu-checks.json',checks)
                    guard()
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
                    log=(ROOT/f'logs/kdltr-seed{seed}.log').open('a')
                    args=[sys.executable,'-u','-m','reproduction.textzoom.kdltr.train','--course','reverse','--teacher','base','--seed',str(seed),'--output',str(folder(seed))]
                    process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);active[seed]=(process,log,gpu)
                status('training' if active else 'waiting',{s:v[2] for s,v in active.items()})
                if pending or active:time.sleep(10)
            for seed in SEEDS:audit(seed)
            guard();status('analyzing')
            subprocess.run([sys.executable,'-m','reproduction.textzoom.kdltr.analyze'],cwd=ROOT,check=True)
            status('estr-evaluation')
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPUS[0],OMP_NUM_THREADS='2')
            state=gpu_state(GPUS[0])
            if not state['processes'] and state['memory_mib']<1024:
                subprocess.run([sys.executable,'-m','reproduction.textzoom.kdltr.estr'],cwd=ROOT,env=env,check=True)
            else:save(OUT/'estr-pending.json',dict(reason='GPU occupied; all training and Dev analysis finished; fixedLast ESTR deferred'))
            guard();save(OUT/'gpu-release.json',[gpu_state(g) for g in GPUS]);status('complete')
        except Exception as error:
            for process,log,gpu in active.values():
                process.terminate();process.wait();log.close()
            status('failed',error=str(error));raise

if __name__=='__main__':main()
