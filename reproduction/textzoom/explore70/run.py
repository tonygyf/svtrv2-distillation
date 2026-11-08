"""Finite development queue: two HMH repeats and one matched adaptive-quality pair."""
import argparse,fcntl,json,os,subprocess,sys,time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.endpoint_suite import guard
from reproduction.textzoom.order_controls.run import GPUS,gpu_state

OUT=ROOT/'reproduction/results/textzoom/explore70-v1'
JOBS=[('End-HMH',43),('End-HMH',44),('AQ-Rank',42),('AQ-Shuffle',42)]

def folder(code,seed):
    parent='textzoom-endpoint' if code=='End-HMH' else 'textzoom-explore70'
    return ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);guard()
    protocol=dict(target='Old Dev837 word accuracy >=70%; exploratory engineering target, not a generalization claim',
        jobs=[dict(code=c,seed=s) for c,s in JOBS],max_formal_runs=4,max_gpus=2,gpu_uuids=GPUS,
        epochs=30,steps=3900,student='Official Tiny/MSR/SGM, unchanged inference; LR only at deployment',
        supervision='main real LR every step, weights0.5/0.5; no KD or new objective; same initialization, LR schedule and batch128',
        adaptive='Previous-epoch training-only length-normalized CTC difficulty; hardest third HR, middle MR, easiest LR; no dev feedback',
        control='Independent randomized assignments with identical per-epoch quality counts and score-computation overhead; same first epoch',
        exposure='Each quality has165220 auxiliary visits over30 epochs, balanced globally; adaptive per-ID counts intentionally need not be10 each',
        selection='Fixed Last primary, earliest maximum dev word accuracy Best separately; never run test here',
        analysis='Report all4 runs. HMH three-seed paired vs S1/doubleLR/reverse. AQ seed42 vs matchedShuffle/doubleLR/mixed; paired image uncertainty only.',
        stop='Stop this queue after4 runs regardless of70% or outcome. No automatic variants, hyperparameter search, extra seeds or test inference.',
        independent_validation='Eligibility/score-access register only until method frozen; no local source is assumed independent without checking transcripts and scene provenance')
    p=OUT/'protocol.json'
    if p.exists():assert read(p)==protocol,'Exploration protocol changed'
    else:save(p,protocol)

def progress(status,active=None,error=None):
    active=active or {};rows=[]
    for code,seed in JOBS:
        p=folder(code,seed);last={}
        if (p/'events.jsonl').exists():
            for line in (p/'events.jsonl').read_text().splitlines():
                try:last=json.loads(line)
                except json.JSONDecodeError:pass
        done=read(p/'completed.json') if (p/'completed.json').exists() else None
        rows.append(dict(code=code,seed=seed,status='complete' if done else 'training' if (code,seed) in active else 'pending',
            epoch=last.get('epoch',0),step=last.get('step',0),last=done.get('last') if done else None,gpu=active.get((code,seed))))
    save(OUT/'progress.json',dict(status=status,jobs=rows,error=error,updated=time.time(),scope='exploratory Dev837 only; no test scores'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['hmh','quality'],required=True);a=p.parse_args();prepare()
    pending=[(c,s) for c,s in JOBS if (c=='End-HMH')==(a.part=='hmh') and not (folder(c,s)/'completed.json').exists()]
    if a.part=='quality':
        assert read(OUT/'preflight.json')['status']=='passed','Quality smoke and equivalence checks required first'
        for path,h in read(OUT/'quality-source-lock.json').items():assert sha(ROOT/path)==h,'New quality source changed after preflight'
    checks=read(OUT/'gpu-checks.json') if (OUT/'gpu-checks.json').exists() else []
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);active={}
        try:
            while pending or active:
                for key,(proc,stream,gpu) in list(active.items()):
                    if proc.poll() is None:continue
                    stream.close();del active[key]
                    if proc.returncode:raise RuntimeError(str(key)+' failed; inspect its log')
                    guard()
                used={x[2] for x in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in used:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>1024 or state['utilization_percent']>5:continue
                    code,seed=pending.pop(0);guard();checks.append(state|dict(code=code,seed=seed));save(OUT/'gpu-checks.json',checks)
                    module='reproduction.textzoom.endpoint_controls.train' if code=='End-HMH' else 'reproduction.textzoom.explore70.train'
                    args=[sys.executable,'-u','-m',module,'--seed',str(seed),'--output',str(folder(code,seed))]
                    args+=['--course','hr-mr-hr'] if code=='End-HMH' else ['--policy','rank' if code=='AQ-Rank' else 'shuffle']
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
                    stream=(ROOT/'logs'/f'explore70-{code}-seed{seed}.log').open('a');proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                    active[code,seed]=(proc,stream,gpu)
                progress('training' if active else 'waiting',{k:v[2] for k,v in active.items()})
                if pending or active:time.sleep(5)
            guard();save(OUT/f'gpu-release-{a.part}.json',[gpu_state(g) for g in GPUS])
            progress('complete' if all((folder(c,s)/'completed.json').exists() for c,s in JOBS) else 'preparing-quality')
        except Exception as e:
            progress('failed',{k:v[2] for k,v in active.items()},str(e));raise

if __name__=='__main__':main()
