"""Run only when the parent factorial meets its pre-registered condition."""
import os,subprocess,sys,time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.order_controls.run import GPUS,gpu_state
from reproduction.textzoom.base_curriculum.run import events
from reproduction.textzoom.drop_path.run import OUT,RUN,guard

SEEDS=[42,43,44]
CODE='Consistency-DualLR'


def launch(module,args,gpu,logname):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
    log=(ROOT/'logs'/('drop-path-'+logname+'.log')).open('a')
    return subprocess.Popen([sys.executable,'-u','-m',module]+args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT),log


def progress(status,active=None):
    active=active or {};jobs=[]
    for seed in SEEDS:
        p=RUN/f'{CODE}-seed{seed}';ev=events(p/'events.jsonl');last=ev[-1] if ev else {}
        jobs.append(dict(seed=seed,status='complete' if (p/'completed.json').exists() else 'training' if seed in active else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),gpu=active.get(seed)))
    save(OUT/'consistency-progress.json',dict(status=status,jobs=jobs,updated=time.time()))


def main():
    parent=(ROOT/'logs/textzoom-suite.lock').resolve()
    held=[]
    for f in (ROOT/f'/proc/{os.getppid()}/fd').glob('*'):
        try:held.append(f.resolve())
        except OSError:pass
    assert parent in held,'Only the factorial parent holding the experiment lock may launch this queue'
    assert read(OUT/'comparison.json')['decision']['consistent_with_mechanism']
    protocol=read(OUT/'consistency-protocol.json')
    for p,h in protocol['sources'].items():assert sha(ROOT/p)==h,p
    guard()
    while True:
        free=[g for g in GPUS if (lambda s:not s['processes'] and s['memory_mib']<1024 and s['utilization_percent']<5)(gpu_state(g))]
        if free:break
        progress('waiting');time.sleep(10)
    if not (OUT/'consistency-calibration.json').exists():
        progress('calibrating');p,log=launch('reproduction.textzoom.drop_path.consistency_calibrate',[],free[0],'consistency-calibration')
        try:assert p.wait()==0,'See logs/drop-path-consistency-calibration.log'
        finally:log.close()
    active={};pending=SEEDS.copy()
    try:
        while pending or active:
            for seed,(p,log,gpu) in list(active.items()):
                if p.poll() is None:continue
                log.close();del active[seed];assert p.returncode==0,f'Consistency seed{seed} failed'
                done=read(RUN/f'{CODE}-seed{seed}/completed.json');assert done['epochs']==30 and done['global_step']==3900 and done['student_updated']
            used={v[2] for v in active.values()}
            for gpu in GPUS:
                if not pending or gpu in used:continue
                state=gpu_state(gpu)
                if state['processes'] or state['memory_mib']>=1024 or state['utilization_percent']>=5:continue
                seed=pending.pop(0);path=RUN/f'{CODE}-seed{seed}'
                if (path/'completed.json').exists():continue
                p,log=launch('reproduction.textzoom.drop_path.consistency_train',['--auxiliary','lr','--seed',str(seed),'--output',str(path)],gpu,f'{CODE}-seed{seed}')
                active[seed]=(p,log,gpu)
            progress('training' if active else 'waiting',{k:v[2] for k,v in active.items()})
            if pending or active:time.sleep(10)
        progress('analyzing');subprocess.run([sys.executable,'-m','reproduction.textzoom.drop_path.consistency_analyze'],cwd=ROOT,check=True)
        guard();progress('complete')
    except Exception:
        progress('failed',{k:v[2] for k,v in active.items()});raise


if __name__=='__main__':main()
