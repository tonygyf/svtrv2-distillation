"""One registered legacy-preserving CTC moment candidate, three seeds, fixed Last."""
import fcntl
import os
import subprocess
import sys
import time
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.base_curriculum.run import guard as historical_guard,events
from reproduction.textzoom.order_controls.run import GPUS,gpu_state
from reproduction.textzoom.staged_aux.run import tensors_equal

OUT=ROOT/'reproduction/results/textzoom/moment-kd'
RUN=ROOT/'reproduction/runs/textzoom-moment-kd'
SEEDS=[42,43,44]
CODE='Moment-Reverse-Base'


def guard():
    historical_guard()
    for path,expected in read(OUT/'protocol.json')['protected'].items():assert sha(ROOT/path)==expected,path
    for path,expected in read(OUT/'protocol.json')['training_sources'].items():assert sha(ROOT/path)==expected,path


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'reproduction/textzoom/length_intervention'
    protocol=dict(seeds=SEEDS,new_formal_runs=3,epochs=30,steps=3900,course='reverse',teacher='official frozen Base HR',student='unchanged official Tiny; same MSR/SGM',
        candidate='D: beta*(historical length-normalized K4 sequence KD + gamma*confidence-weighted SmoothL1 expected CTC transcript length); keep old term, confidence, sampler and warmup',
        expected_length='sum_t sum_k_nonblank p_t(k)*(1-p_previous(k)), previous zero at first frame; exact expectation under independent CTC path probabilities; no cross-image frame alignment',
        references=dict(A='Order-Reverse',B='KD-Reverse-Base',C='Norm-Reverse-Base'),
        calibration=dict(seed=20261113,logical_batches=8,batch_size=128,selection='first eight full logical batches in deterministic epoch1 train sampler',
          rule='gamma=RMS(grad old)/RMS(grad moment); beta=RMS(grad old)/RMS(grad old+gamma*grad moment); one pair of constants shared by all seeds/steps',
          no_optimizer_updates=True,no_dev_or_test=True,no_grid_search=True),
        decision=dict(primary='D vs B fixed Last; CER mean improvement >=0.3 pp, >=2/3 improved seeds, word mean nondeclining',
          secondary='Compare D vs A Reverse separately; do not claim beating course unless both means improve; uncertainty reported',
          failure='Report all results; no automatic extra variant or tuning'),
        estr='Evaluate exactly three fixed Last models once after training; already exposed ESTR60, report only and no tuning; do not evaluate C',
        no_official_textzoom_test=True,selection='fixed Last primary; Best auxiliary by Dev word accuracy',max_parallel_gpus=2,
        protected=read(ROOT/'reproduction/results/error-attribution-20261113/probe-protocol.json')['protected'],
        training_sources={str(p.relative_to(ROOT)):sha(p) for p in source.glob('*.py') if p.name in ['train.py','loss.py','calibrate.py']},registered_at=time.time())
    if not (OUT/'protocol.json').exists():save(OUT/'protocol.json',protocol)
    guard()


def command(module,args,gpu,logname):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
    path=ROOT/'logs'/('moment-kd-'+logname+'.log')
    stream=path.open('a')
    process=subprocess.Popen([sys.executable,'-u','-m',module]+args,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    return process,stream


def execute(module,args,gpu,name):
    p,log=command(module,args,gpu,name)
    try:assert p.wait()==0,'See logs/moment-kd-'+name+'.log'
    finally:log.close()


def train_args(seed,out,smoke=False,mode='moment'):
    args=['--course','reverse','--teacher','base','--seed',str(seed),'--output',str(out)]
    if mode is not None:args+=['--loss-mode',mode]
    if smoke:args+=['--smoke-steps','3']
    return args


def preflight():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_moment_kd','-v'],check=True)
    if (OUT/'preflight.json').exists():return
    state=gpu_state(GPUS[0]);assert not state['processes'] and state['memory_mib']<1024 and state['utilization_percent']<5
    save(OUT/'gpu-check.json',state)
    old=RUN/'diagnostics/original';new=RUN/'diagnostics/replay'
    execute('reproduction.textzoom.base_curriculum.train',train_args(42,old,True,None),GPUS[0],'original')
    execute('reproduction.textzoom.moment_kd.train',train_args(42,new,True,'historical'),GPUS[0],'replay')
    a=torch.load(old/'last.pth',map_location='cpu',weights_only=False);b=torch.load(new/'last.pth',map_location='cpu',weights_only=False)
    exact={k:tensors_equal(a[k],b[k]) for k in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda']}
    assert all(exact.values()),exact
    del a,b
    execute('reproduction.textzoom.moment_kd.calibrate',[],GPUS[0],'calibration')
    smoke=RUN/'diagnostics/moment'
    execute('reproduction.textzoom.moment_kd.train',train_args(42,smoke,True),GPUS[0],'moment')
    done=read(smoke/'completed.json');grads=[r for r in events(smoke/'events.jsonl') if r['event']=='gradient_diagnostic']
    assert done['teacher_unchanged'] and done['student_updated'] and grads and grads[0]['combined_kd_grad_norm']>0
    save(OUT/'preflight.json',dict(status='passed',historical_three_step_exact=exact,calibration_train_only=True,
        calibrated_constants={k:read(OUT/'calibration.json')[k] for k in ['beta','gamma']},moment_kd_gradient_positive=True,tests=3))
    guard()


def progress(status,active=None,error=None):
    active=active or {};jobs=[]
    for seed in SEEDS:
        out=RUN/f'{CODE}-seed{seed}';ev=events(out/'events.jsonl');last=ev[-1] if ev else {}
        done=(out/'completed.json').exists()
        jobs.append(dict(code=CODE,seed=seed,status='complete' if done else 'training' if seed in active else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),gpu=active.get(seed)))
    save(OUT/'progress.json',dict(status=status,jobs=jobs,error=error,updated=time.time()))


def main():
    prepare()
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active={};pending=SEEDS.copy()
        try:
            progress('checking');preflight()
            while pending or active:
                for seed,(p,stream,gpu) in list(active.items()):
                    if p.poll() is None:continue
                    stream.close();del active[seed]
                    assert p.returncode==0,f'seed{seed} failed'
                    done=read(RUN/f'{CODE}-seed{seed}/completed.json')
                    assert done['epochs']==30 and done['global_step']==3900 and done['teacher_unchanged'] and done['student_updated']
                used={v[2] for v in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in used:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>=1024 or state['utilization_percent']>=5:continue
                    seed=pending.pop(0);out=RUN/f'{CODE}-seed{seed}'
                    if (out/'completed.json').exists():continue
                    p,stream=command('reproduction.textzoom.moment_kd.train',train_args(seed,out),gpu,f'seed{seed}')
                    active[seed]=(p,stream,gpu)
                progress('training' if active else 'waiting',{s:v[2] for s,v in active.items()})
                if pending or active:time.sleep(10)
            guard();progress('analyzing')
            subprocess.run([sys.executable,'-m','reproduction.textzoom.moment_kd.analyze'],cwd=ROOT,check=True)
            execute('reproduction.textzoom.moment_kd.evaluate_estr',[],GPUS[0],'estr')
            release=[gpu_state(g) for g in GPUS];assert all(not s['processes'] for s in release)
            save(OUT/'gpu-release.json',dict(released=True,states=release));guard();progress('complete')
        except Exception as e:
            progress('failed',{s:v[2] for s,v in active.items()},str(e));raise


if __name__=='__main__':main()
