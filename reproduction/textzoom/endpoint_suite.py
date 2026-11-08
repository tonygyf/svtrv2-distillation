"""Finite endpoint/computation controls, at most two idle GPUs."""
import fcntl,json,os,subprocess,sys,time
import torch
from reproduction.textzoom.order_repeat import guard as historical_guard
from reproduction.textzoom.order_controls.run import ROOT,GPUS,gpu_state
from reproduction.textzoom.staged_aux.run import tensors_equal
from reproduction.textzoom.e3_pilot import read,save,sha
OUT=ROOT/'reproduction/results/textzoom/endpoint-controls'
RUN=ROOT/'reproduction/runs/textzoom-endpoint'
JOBS=[('Domain-L',43,None),('Domain-L',44,None),('End-HLM',42,'hr-lr-mr'),('End-MLH',42,'mr-lr-hr'),('End-HMH',42,'hr-mr-hr')]

def folder_for(code,seed):
    base='textzoom-endpoint' if code.startswith('End-') else 'textzoom-order' if code.startswith('Order-') else 'textzoom-domain' if code.startswith('Domain-') else 'textzoom-aligned' if code=='Aligned-E1' else 'textzoom-staged-aux'
    return ROOT/f'reproduction/runs/{base}/{code}-seed{seed}'
def guard():
    historical_guard()
    for key,digest in read(OUT/'source-lock.json').items():assert sha(ROOT/key)==digest,'Protected endpoint/history changed: '+key
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'source-lock.json').exists():
        protected={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'reproduction/textzoom/endpoint_controls').glob('*.py')}
        for code,seed in [('Domain-L',42)]:
            for name in ['config.json','completed.json','events.jsonl','last.pth','best.pth','last-dev-predictions.jsonl','best-dev-predictions.jsonl']:
                p=folder_for(code,seed)/name;protected[str(p.relative_to(ROOT))]=sha(p)
        for name in ['comparison.json','中文总结报告.md']:
            p=ROOT/'reproduction/results/textzoom/order-repeat'/name;protected[str(p.relative_to(ROOT))]=sha(p)
        save(OUT/'source-lock.json',protected)
        save(OUT/'protocol.json',dict(jobs=[dict(code=c,seed=s,course=q) for c,s,q in JOBS],epochs=30,steps=3900,primary='fixed Last development CER, word accuracy jointly reported; Best separate',gpu_uuids=GPUS,max_gpus=2,no_kd=True,no_tuning=True,no_test_inference=True,main='Unchanged official Tiny/MSR/SGM/optimizer/scheduler, primary realLR throughout, main/auxiliary weights0.5/0.5',mechanisms=[dict(candidate='End-HMH',control='StageAux-S1',prefix='HR10 MR10 identical',question='Only final10 auxiliary HR vs LR; conditional on this common prefix. Total domain composition changes, so no universal endpoint effect claim.'),dict(candidate='End-MLH',control='Order-Reverse',prefix='both end HR10; each domain10',question='Whether earlier LR/MR order matters when final HR and exposure are matched'),dict(candidate='End-HLM',control='StageAux-S1',prefix='both start HR10; each domain10',question='Swap middle/final LR/MR; not an isolated final-domain intervention')],references='Reverse/E1/S1 three seeds reused; doubleLR seeds43/44 added through unchanged domain_transfer.train',screening_rule='Only seed42 for new endpoint controls. Absolute Last CER difference >=0.3pp OR absolute word difference >=0.6pp flags a mechanism contrast for potential paired replication; this is resource screening, not efficacy/significance/equivalence. No automatic extra runs regardless of result.',limits='Reused development837; auxiliaryLR uses epoch-dependent PARSeq. Exposure matching does not match auxiliary augmented instances. No adaptive controller, independent test or publication claim.'))
    guard()

def refresh(state,active=None,error=None):
    active=active or {};jobs=[]
    for code,seed,course in JOBS:
        folder=folder_for(code,seed);rows=[]
        if (folder/'events.jsonl').exists():
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:pass
        last=rows[-1] if rows else {};done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        jobs.append(dict(code=code,seed=seed,course=course,status='complete' if done else 'training' if (code,seed) in active else 'pending',gpu=active.get((code,seed)),epoch=last.get('epoch',0),step=last.get('step',0),last=done['last'] if done else None))
    save(OUT/'progress.json',dict(status=state,jobs=jobs,error=error,updated=time.time()))

def preflight():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_endpoint_controls','-v'],check=True)
    state=gpu_state(GPUS[0]);assert not state['processes'] and state['memory_mib']<1024 and state['utilization_percent']<=5
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=GPUS[0];env['OMP_NUM_THREADS']='2'
    folder=RUN/'diagnostics/shared-HR-prefix';args=[sys.executable,'-m','reproduction.textzoom.endpoint_controls.train','--course','hr-mr-hr','--seed','42','--output',str(folder),'--smoke-steps','3']
    with (ROOT/'logs/endpoint-preflight.log').open('a') as log:subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    a=torch.load(folder/'last.pth',map_location='cpu',weights_only=False);b=torch.load(ROOT/'reproduction/runs/textzoom-order/diagnostics/forward/last.pth',map_location='cpu',weights_only=False)
    assert all(tensors_equal(a[k],b[k]) for k in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda'])
    save(OUT/'preflight.json',dict(status='passed',unit_tests=2,training_body_AST_identical=True,first3_updates_exact_state_optimizer_scheduler_rng_match_original_S1=True,smoke_steps=3,test_inference=False))

def main():
    prepare()
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);active={};pending=list(JOBS);checks=[]
        try:
            refresh('checking')
            if not (OUT/'preflight.json').exists():preflight()
            while pending or active:
                for key,(process,log,gpu) in list(active.items()):
                    if process.poll() is None:continue
                    log.close();del active[key]
                    if process.returncode:raise RuntimeError(str(key)+' failed; inspect separate log')
                    guard()
                assigned={v[2] for v in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in assigned:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>1024 or state['utilization_percent']>5:continue
                    code,seed,course=pending.pop(0);folder=folder_for(code,seed)
                    if (folder/'completed.json').exists():continue
                    guard();checks.append(state|dict(code=code,seed=seed));save(OUT/'gpu-checks.json',checks)
                    module='reproduction.textzoom.endpoint_controls.train' if course else 'reproduction.textzoom.domain_transfer.train'
                    args=[sys.executable,'-u','-m',module,'--seed',str(seed),'--output',str(folder)]+(['--course',course] if course else ['--auxiliary','lr'])
                    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu;env['OMP_NUM_THREADS']='2'
                    log=(ROOT/'logs'/f'endpoint-{code}-seed{seed}.log').open('a');process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    active[code,seed]=(process,log,gpu)
                refresh('training' if active else 'waiting',{k:v[2] for k,v in active.items()})
                if pending or active:time.sleep(10)
            guard();refresh('auditing');env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['OMP_NUM_THREADS']='2'
            for module in ['reproduction.textzoom.endpoint_audit','reproduction.textzoom.endpoint_analysis']:subprocess.run([sys.executable,'-m',module],cwd=ROOT,env=env,check=True)
            release=[gpu_state(g) for g in GPUS];assert all(not r['processes'] for r in release);save(OUT/'gpu-release.json',release);guard();refresh('complete')
        except Exception as e:refresh('failed',{k:v[2] for k,v in active.items()},str(e));raise
if __name__=='__main__':main()
