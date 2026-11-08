"""Three fixed seed42 controls, at most two idle GPUs; historical trainers untouched."""
import fcntl,json,os,subprocess,sys,time
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.staged_repeat import guard as historical_guard
from reproduction.textzoom.staged_aux.run import tensors_equal
from reproduction.textzoom.order_controls.train import code_for
OUT=ROOT/'reproduction/results/textzoom/order-controls';RUN=ROOT/'reproduction/runs/textzoom-order'
GPUS=['GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309','GPU-5900f330-83ab-510f-8948-89a73d5ec1a9']
COURSES=['reverse','mr','mixed']

def gpu_state(gpu):
    processes=subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).strip()
    values=subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return dict(uuid=gpu,processes=processes,memory_mib=int(values[0]),utilization_percent=int(values[1]),time=time.time())

def guard():
    historical_guard()
    for path,h in read(OUT/'source-lock.json').items():assert sha(ROOT/path)==h,'Order source changed: '+path

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'source-lock.json').exists():
        save(OUT/'source-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'reproduction/textzoom/order_controls').glob('*.py'))})
    guard()
    if not (OUT/'protocol.json').exists():save(OUT/'protocol.json',dict(seed=42,new_courses=COURSES,reused='StageAux-S1, Domain-H, Domain-L and Aligned-E1 seed42; no reruns',epochs=30,steps=3900,primary='fixed Last development CER with word accuracy jointly reported; Best auxiliary',main='Real LR every update; official SGM/MSR/optimizer/loss unchanged',auxiliary='reverse LR10 MR10 HR10; fixed MR30; per-image balanced mixed HR10 MR10 LR10 with random order over30 visits',mixed='Private NumPy generator seed42+20261108; exact ten visits of each auxiliary domain for each training ID; main order/augmentation/model RNG untouched',weights='main0.5 auxiliary0.5 all3900 updates;2 supervised forwards per microbatch;MR unchanged3/16',gpu_uuids=GPUS,max_parallel_gpus=2,no_test_inference=True,no_tuning=True,no_adaptive_controller=True,continuation='Only single-seed mechanism screen in this queue. Inspect S1 vs mixed/reverse to assess order; prioritize balanced mixed replication before any adaptive controller. No automatic seed expansion or new module.'))

def launch(course,gpu,diagnostic=None):
    folder=RUN/('diagnostics/'+diagnostic if diagnostic else f'{code_for(course)}-seed42')
    args=[sys.executable,'-u','-m','reproduction.textzoom.order_controls.train','--course',course,'--seed','42','--output',str(folder)]
    if diagnostic:args+=['--smoke-steps','3']
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu;env['OMP_NUM_THREADS']='2'
    log=(ROOT/'logs'/f'order-{folder.name}.log').open('a');process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    return process,log,folder

def preflight():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_order_controls','-v'],check=True)
    checks=[]
    for course,gpu in [('forward',GPUS[0]),('mixed',GPUS[1])]:
        state=gpu_state(gpu);assert not state['processes'] and state['memory_mib']<1024,'GPU is occupied during diagnostic'
        process,log,folder=launch(course,gpu,diagnostic=course)
        try:assert process.wait()==0,course+' diagnostic failed'
        finally:log.close()
        done=read(folder/'completed.json');assert done['student_updated'] and done['inference_parameters']==5128255 and done['smoke']
        if course=='forward':
            new=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
            reference=ROOT/'reproduction/runs/textzoom-staged-aux/diagnostics/phase1-False/last.pth';old=torch.load(reference,map_location='cpu',weights_only=False)
            assert all(tensors_equal(old[k],new[k]) for k in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda'])
            del old,new
        checks.append(dict(course=course,gpu=gpu,passed=True,forward_exactly_matches_original_S1=course=='forward'))
    save(OUT/'preflight.json',dict(status='passed',unit_tests=2,checks=checks,test_inference=False))

def status(state,active=None,error=None):
    active=active or {};jobs=[]
    for course in COURSES:
        code=code_for(course);folder=RUN/f'{code}-seed42';events=[]
        if (folder/'events.jsonl').exists():
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
        last=events[-1] if events else {};done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        jobs.append(dict(code=code,course=course,seed=42,gpu=active.get(course),status='complete' if done else 'training' if course in active else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),last=done['last'] if done else None))
    references=[]
    for code,parent in [('StageAux-S1','textzoom-staged-aux'),('Domain-H','textzoom-domain'),('Domain-L','textzoom-domain'),('Aligned-E1','textzoom-aligned')]:
        done=read(ROOT/f'reproduction/runs/{parent}/{code}-seed42/completed.json');references.append(dict(code=code,seed=42,status='complete',last=done['last']))
    save(OUT/'suite.json',dict(status=state,jobs=jobs,references=references,error=error,updated=time.time(),scope='seed42 only; order/composition controls, no adaptive controller or KD; no test inference'))

def main():
    prepare()
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);active={};pending=list(COURSES);checks=[]
        try:
            status('checking')
            if not (OUT/'preflight.json').exists():preflight()
            while pending or active:
                for course,item in list(active.items()):
                    process,log,gpu=item
                    if process.poll() is None:continue
                    log.close();del active[course]
                    if process.returncode:raise RuntimeError(course+' failed')
                    guard()
                assigned={item[2] for item in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in assigned:continue
                    guard();state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>1024 or state['utilization_percent']>5:continue
                    course=pending.pop(0);checks.append(state|dict(course=course));save(OUT/'gpu-checks.json',checks)
                    folder=RUN/f'{code_for(course)}-seed42'
                    if (folder/'completed.json').exists():continue
                    process,log,_=launch(course,gpu);active[course]=(process,log,gpu)
                status('training' if active else 'waiting',{c:v[2] for c,v in active.items()})
                if pending or active:time.sleep(10)
            status('auditing');guard()
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['OMP_NUM_THREADS']='2'
            subprocess.run([sys.executable,'-m','reproduction.textzoom.order_analysis'],cwd=ROOT,env=env,check=True)
            release=[gpu_state(g) for g in GPUS];assert all(not r['processes'] for r in release);save(OUT/'gpu-release.json',release);guard();status('complete')
        except Exception as e:
            # Keep any already-running child/log intact for diagnosis; never kill unrelated GPU processes.
            status('failed',{c:v[2] for c,v in active.items()},str(e));raise
if __name__=='__main__':main()
