"""One registered reduction intervention, three seeds, no test evaluation."""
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

OUT=ROOT/'reproduction/results/textzoom/length-intervention'
RUN=ROOT/'reproduction/runs/textzoom-length-intervention'
SEEDS=[42,43,44]
CODE='Norm-Reverse-Base'


def guard():
    historical_guard()
    for path,expected in read(OUT/'protocol.json')['protected'].items():assert sha(ROOT/path)==expected,path
    for path,expected in read(OUT/'protocol.json')['training_sources'].items():assert sha(ROOT/path)==expected,path


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'reproduction/textzoom/length_intervention'
    protocol=dict(seeds=SEEDS,new_formal_runs=3,epochs=30,steps=3900,course='reverse',teacher='official frozen Base HR',student='unchanged official Tiny; same MSR/SGM',
        intervention='C: raw K4 sampled-transcript CTC NLL times one train-only RMS-gradient-calibrated constant; remove only inner sampled-length divisor. Keep greedy-length confidence weighting unchanged.',
        references=dict(A='Order-Reverse',B='KD-Reverse-Base'),
        calibration=dict(seed=20261113,logical_batches=8,batch_size=128,selection='first eight full logical batches in deterministic epoch1 train sampler',
          rule='alpha=sqrt(sum ||grad KD_old||^2 / sum ||grad KD_raw||^2) at fixed original Tiny initialization on shared encoder+CTC parameters; one constant shared across all seeds/steps',
          no_optimizer_updates=True,no_dev_or_test=True,no_grid_search=True),
        gradient_logging='first logical batch each epoch; main CTC, full two-view supervision, old KD and new KD at same C state; norms and cosines; effective coefficient recorded',
        decision=dict(primary='C vs B paired fixedLast',support_pattern='mean deletion count decreases and at least2/3 seeds decrease; mean per-image absolute length error does not increase; mean CER improves with at least2/3 seeds improving; mean word accuracy does not decline',
          strength='Report paired image and crossed seed/image uncertainty; a passing pattern alone is exploratory support, not conclusive causation.',
          error_tradeoff='Deletion improvement without CER/word improvement is an error-type tradeoff.',
          no_effect='Otherwise evidence does not support sampled-length normalization as the dominant cause.'),
        no_test_inference=True,no_estr_inference=True,no_new_modules=True,selection='fixed Last primary; Best auxiliary selected only by Dev word accuracy',
        max_parallel_gpus=2,protected=read(ROOT/'reproduction/results/error-attribution-20261113/probe-protocol.json')['protected'],
        training_sources={str(p.relative_to(ROOT)):sha(p) for p in source.glob('*.py') if p.name in ['train.py','loss.py','calibrate.py']},registered_at=time.time())
    if not (OUT/'protocol.json').exists():save(OUT/'protocol.json',protocol)
    guard()


def command(module,args,gpu,logname):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
    path=ROOT/'logs'/('length-intervention-'+logname+'.log')
    stream=path.open('a')
    process=subprocess.Popen([sys.executable,'-u','-m',module]+args,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
    return process,stream


def execute(module,args,gpu,name):
    p,log=command(module,args,gpu,name)
    try:assert p.wait()==0,'See logs/length-intervention-'+name+'.log'
    finally:log.close()


def train_args(seed,out,smoke=False,mode='raw-scaled'):
    args=['--course','reverse','--teacher','base','--seed',str(seed),'--output',str(out)]
    if mode is not None:args+=['--normalization',mode]
    if smoke:args+=['--smoke-steps','3']
    return args


def preflight():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_length_intervention','-v'],check=True)
    if (OUT/'preflight.json').exists():return
    state=gpu_state(GPUS[0]);assert not state['processes'] and state['memory_mib']<1024 and state['utilization_percent']<5
    save(OUT/'gpu-check.json',state)
    old=RUN/'diagnostics/original';new=RUN/'diagnostics/replay'
    execute('reproduction.textzoom.base_curriculum.train',train_args(42,old,True,None),GPUS[0],'original')
    execute('reproduction.textzoom.length_intervention.train',train_args(42,new,True,'historical'),GPUS[0],'replay')
    a=torch.load(old/'last.pth',map_location='cpu',weights_only=False);b=torch.load(new/'last.pth',map_location='cpu',weights_only=False)
    exact={k:tensors_equal(a[k],b[k]) for k in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda']}
    assert all(exact.values()),exact
    del a,b
    execute('reproduction.textzoom.length_intervention.calibrate',[],GPUS[0],'calibration')
    smoke=RUN/'diagnostics/raw-scaled'
    execute('reproduction.textzoom.length_intervention.train',train_args(42,smoke,True),GPUS[0],'raw-scaled')
    done=read(smoke/'completed.json');grads=[r for r in events(smoke/'events.jsonl') if r['event']=='gradient_diagnostic']
    assert done['teacher_unchanged'] and done['student_updated'] and grads and grads[0]['scaled_kd_grad_norm']>0
    save(OUT/'preflight.json',dict(status='passed',historical_three_step_exact=exact,calibration_train_only=True,
        calibrated_constant=read(OUT/'calibration.json')['scale'],raw_scaled_kd_gradient_positive=True,tests=2))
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
                    p,stream=command('reproduction.textzoom.length_intervention.train',train_args(seed,out),gpu,f'seed{seed}')
                    active[seed]=(p,stream,gpu)
                progress('training' if active else 'waiting',{s:v[2] for s,v in active.items()})
                if pending or active:time.sleep(10)
            guard();progress('analyzing')
            subprocess.run([sys.executable,'-m','reproduction.textzoom.length_intervention.analyze'],cwd=ROOT,check=True)
            release=[gpu_state(g) for g in GPUS];assert all(not s['processes'] for s in release)
            save(OUT/'gpu-release.json',dict(released=True,states=release));guard();progress('complete')
        except Exception as e:
            progress('failed',{s:v[2] for s,v in active.items()},str(e));raise


if __name__=='__main__':main()
