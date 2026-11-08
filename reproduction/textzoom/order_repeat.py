"""Four authorized repetitions through the immutable quality-order trainer."""
import fcntl,json,os,subprocess,sys,time
from reproduction.textzoom.order_controls.run import ROOT,RUN,GPUS,gpu_state,guard as original_guard
from reproduction.textzoom.order_controls.train import code_for
from reproduction.textzoom.e3_pilot import read,save,sha
OUT=ROOT/'reproduction/results/textzoom/order-repeat'
JOBS=[(course,seed) for seed in [43,44] for course in ['reverse','mixed']]

def guard():
    original_guard()
    for path,digest in read(OUT/'protected.json').items():assert sha(ROOT/path)==digest,'Historical artifact changed: '+path

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'protected.json').exists():
        protected={}
        for course in ['reverse','mixed']:
            folder=RUN/f'{code_for(course)}-seed42'
            for name in ['config.json','completed.json','events.jsonl','last.pth','best.pth','last-dev-predictions.jsonl','best-dev-predictions.jsonl']:
                p=folder/name;protected[str(p.relative_to(ROOT))]=sha(p)
        save(OUT/'protected.json',protected)
        save(OUT/'protocol.json',dict(jobs=[dict(course=c,seed=s) for c,s in JOBS],reuse_seed42=True,epochs=30,steps=3900,max_gpus=2,gpu_uuids=GPUS,primary='fixed Last development CER; word accuracy jointly reported; Best separate',no_test_inference=True,no_tuning=True,no_kd=True,comparisons=['Reverse vs S1','Mixed vs S1','Mixed vs H','Mixed vs E1','Mixed vs double-LR: seed42 only'],exposures='Every training ID HR10/MR10/LR10; primary LR30. Primary augmentation stream identical to same-seed S1. Auxiliary LR uses current-epoch PARSeq, so specific auxiliary augmented instances differ by schedule.',continuation='Stop this queue after exactly four additional runs. No adaptive controller or further developer-set algorithm selection. Report uncertainty before deciding any independent-validation work.'))
    guard()

def refresh(state,active=None,error=None):
    active=active or {};jobs=[]
    for course,seed in JOBS:
        folder=RUN/f'{code_for(course)}-seed{seed}';rows=[]
        if (folder/'events.jsonl').exists():
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:pass
        last=rows[-1] if rows else {};done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        jobs.append(dict(code=code_for(course),seed=seed,course=course,status='complete' if done else 'training' if (course,seed) in active else 'pending',gpu=active.get((course,seed)),epoch=last.get('epoch',0),step=last.get('step',0),last=done['last'] if done else None))
    save(OUT/'progress.json',dict(status=state,jobs=jobs,error=error,updated=time.time()))

def main():
    prepare()
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);pending=list(JOBS);active={};checks=[]
        try:
            assert read(ROOT/'reproduction/results/textzoom/order-controls/preflight.json')['status']=='passed'
            while pending or active:
                for job,(process,log,gpu) in list(active.items()):
                    if process.poll() is None:continue
                    log.close();del active[job]
                    if process.returncode:raise RuntimeError(f'{job} failed; inspect separate log')
                    guard()
                assigned={v[2] for v in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in assigned:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>1024 or state['utilization_percent']>5:continue
                    course,seed=pending.pop(0);folder=RUN/f'{code_for(course)}-seed{seed}'
                    if (folder/'completed.json').exists():continue
                    guard();checks.append(state|dict(course=course,seed=seed));save(OUT/'gpu-checks.json',checks)
                    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu;env['OMP_NUM_THREADS']='2'
                    log=(ROOT/'logs'/f'order-repeat-{code_for(course)}-seed{seed}.log').open('a')
                    args=[sys.executable,'-u','-m','reproduction.textzoom.order_controls.train','--course',course,'--seed',str(seed),'--output',str(folder)]
                    process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);active[course,seed]=(process,log,gpu)
                refresh('training' if active else 'waiting',{k:v[2] for k,v in active.items()})
                if pending or active:time.sleep(10)
            refresh('auditing');guard()
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['OMP_NUM_THREADS']='2'
            subprocess.run([sys.executable,'-m','reproduction.textzoom.order_repeat_audit'],cwd=ROOT,env=env,check=True)
            subprocess.run([sys.executable,'-m','reproduction.textzoom.order_repeat_analysis'],cwd=ROOT,env=env,check=True)
            release=[gpu_state(g) for g in GPUS];assert all(not r['processes'] for r in release)
            save(OUT/'gpu-release.json',release);guard();refresh('complete')
        except Exception as e:
            refresh('failed',{k:v[2] for k,v in active.items()},str(e));raise
if __name__=='__main__':main()
