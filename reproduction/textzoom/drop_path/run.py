"""Registered five-seed 2x2: bounded two-GPU queue, conditional continuation."""
import fcntl,os,subprocess,sys,time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.base_curriculum.run import events
from reproduction.textzoom.moment_kd.run import guard as history_guard
from reproduction.textzoom.order_controls.run import GPUS,gpu_state

OUT=ROOT/'reproduction/results/textzoom/drop-path-factorial'
RUN=ROOT/'reproduction/runs/textzoom-drop-path'
SEEDS=[42,43,44,123,2024]


def jobs():
    for branch in ['e1','dual']:
        for seed in [123,2024]:yield branch,'default',seed
        for seed in SEEDS:yield branch,'zero',seed


def name(branch,mode):return 'DP'+('Default' if mode=='default' else 'Zero')+'-'+('E1' if branch=='e1' else 'DualLR')


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    check=read(OUT/'three-step-diagnostic.json');assert check['steps'][-1]['step']==3 and check['exact_equal']
    if not (OUT/'protocol.json').exists():
        files=[ROOT/'reproduction/textzoom/drop_path/train.py',ROOT/'reproduction/textzoom/aligned/train.py',ROOT/'reproduction/textzoom/domain_transfer/train.py',ROOT/'reproduction/textzoom/aligned/components.py',ROOT/'reproduction/textzoom/geometry/data.py']
        save(OUT/'protocol.json',dict(seeds=SEEDS,new_runs=14,epochs=30,steps=3900,max_gpus=2,reused=dict(e1='Aligned-E1 seed42/43/44',dual='Domain-L seed42/43/44'),
            default='exact historical entry and default model; only method name/output location differ',zero='set every instantiated DropPath.drop_prob to 0 after loading initial weights; all other architecture and training settings unchanged',
            selection='fixed Last primary, Best by Dev word accuracy stored for reference',no_test_or_estr=True,
            criterion='default Dual-E1 word >= +0.3pp OR CER improvement >=0.15pp; zero-column absolute word gap <=0.15pp; otherwise no mechanism confirmation',
            caution='BN is updated once vs twice in both columns; the 2x2 cannot isolate DropPath sampling from changed BN buffers or their interaction. Five seeds on reused Dev837 remain exploratory.',
            continuation='run exactly 3 consistency seeds only if default benefit and zero-column gate both pass; otherwise stop without new variants',
            source_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},three_step_sha256=sha(OUT/'three-step-diagnostic.json'),registered_at=time.time()))
    guard()


def guard():
    history_guard();p=read(OUT/'protocol.json')
    for path,digest in p['source_sha256'].items():assert sha(ROOT/path)==digest,path
    assert sha(OUT/'three-step-diagnostic.json')==p['three_step_sha256']


def progress(status,active=None,error=None):
    active=active or {};result=[]
    for branch,mode,seed in jobs():
        code=name(branch,mode);path=RUN/f'{code}-seed{seed}';ev=events(path/'events.jsonl');last=ev[-1] if ev else {}
        key=(branch,mode,seed)
        result.append(dict(code=code,branch=branch,drop_path=mode,seed=seed,status='complete' if (path/'completed.json').exists() else 'training' if key in active else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),gpu=active.get(key)))
    save(OUT/'progress.json',dict(status=status,jobs=result,error=error,updated=time.time()))


def main():
    prepare()
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active={};pending=list(jobs())
        try:
            while pending or active:
                for key,(process,log,gpu) in list(active.items()):
                    if process.poll() is None:continue
                    log.close();del active[key];assert process.returncode==0,f'{key} failed; see logs/drop-path-*'
                    branch,mode,seed=key;done=read(RUN/f'{name(branch,mode)}-seed{seed}/completed.json')
                    assert done['epochs']==30 and done['global_step']==3900 and done['student_updated']
                used={p[2] for p in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in used:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>=1024 or state['utilization_percent']>=5:continue
                    key=pending.pop(0);branch,mode,seed=key;code=name(branch,mode);path=RUN/f'{code}-seed{seed}'
                    if (path/'completed.json').exists():continue
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2')
                    log=(ROOT/'logs'/f'drop-path-{code}-seed{seed}.log').open('a')
                    p=subprocess.Popen([sys.executable,'-u','-m','reproduction.textzoom.drop_path.train','--branch',branch,'--drop-path',mode,'--seed',str(seed),'--output',str(path)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    active[key]=(p,log,gpu)
                progress('training' if active else 'waiting',{k:v[2] for k,v in active.items()})
                if pending or active:time.sleep(10)
            guard();progress('analyzing')
            subprocess.run([sys.executable,'-m','reproduction.textzoom.drop_path.analyze'],cwd=ROOT,check=True)
            guard();result=read(OUT/'comparison.json')
            if result['decision']['consistent_with_mechanism']:
                progress('consistency')
                subprocess.run([sys.executable,'-m','reproduction.textzoom.drop_path.consistency_run'],cwd=ROOT,check=True)
            save(OUT/'gpu-release.json',dict(states=[gpu_state(g) for g in GPUS],finished=True));progress('complete')
        except Exception as e:progress('failed',{k:v[2] for k,v in active.items()},str(e));raise


if __name__=='__main__':main()
