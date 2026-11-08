"""Four preregistered paired repeats of the unchanged quality-assignment trainer."""
import fcntl,json,os,subprocess,sys,time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.explore70.run import folder,guard
from reproduction.textzoom.order_controls.run import GPUS,gpu_state

OUT=ROOT/'reproduction/results/textzoom/aq-repeat'
JOBS=[(code,seed) for seed in [43,44] for code in ['AQ-Rank','AQ-Shuffle']]
ORIGINAL=ROOT/'reproduction/results/textzoom/explore70-v1'

def check_sources():
    guard()
    for p,h in read(ORIGINAL/'quality-source-lock.json').items():assert sha(ROOT/p)==h,'Frozen quality trainer changed: '+p
    for code in ['AQ-Rank','AQ-Shuffle']:
        for name in ['config.json','completed.json','events.jsonl','last.pth','best.pth','last-dev-predictions.jsonl','best-dev-predictions.jsonl','quality-trace.npz']:
            key=str((folder(code,42)/name).relative_to(ROOT));assert sha(ROOT/key)==read(OUT/'seed42-lock.json')[key],key

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'seed42-lock.json').exists():save(OUT/'seed42-lock.json',{str(p.relative_to(ROOT)):sha(p) for c in ['AQ-Rank','AQ-Shuffle'] for p in [folder(c,42)/name for name in ['config.json','completed.json','events.jsonl','last.pth','best.pth','last-dev-predictions.jsonl','best-dev-predictions.jsonl','quality-trace.npz']]})
    d=read(ROOT/'reproduction/results/textzoom/aq-diagnosis/diagnosis.json')
    protocol=dict(new_jobs=[dict(code=c,seed=s) for c,s in JOBS],reused_seeds=[42],max_new_runs=4,max_gpus=2,gpu_uuids=GPUS,
        code='Unmodified reproduction.textzoom.explore70.train; all source SHA256 locked from original preflight',
        epochs=30,steps=3900,batch_size=128,weights=[.5,.5],main_realLR=True,official_Tiny_MSR_SGM=True,MR_fraction=.1875,
        known_seed42=dict(CER_improvement_pp=.348594004183128,word_change_pp=-.23894862604540024,last5_CER_mean=d['last5']['mean_CER_improvement_pp']),
        rationale='Exploratory seed42 character signal with unresolved word trade-off; train-difficulty association does not prove optimal quality. New seeds test replication, not a new algorithm.',
        primary='Paired AQ-Rank vs AQ-Shuffle, fixed Last. CER primary, word accuracy jointly required to claim overall improvement; Best separately by dev word accuracy.',
        secondary='Paired same seeds with existing doubleLR; reverse and fixed courses are descriptive references',
        uncertainty='Shared-ID image and crossed seed-image bootstrap; report all individual seeds, directions and uncertainty; Dev837 reused, no confirmatory significance or independent generalization claim',
        decision='If CER direction is inconsistent or mean word accuracy decreases, pause this hard-to-HR mapping. Consistent CER alone is only a character-error candidate, not success at70% words. Never add variants/seeds/epochs automatically.',
        no_algorithm_changes=True,no_test_or_ESTR_inference=True,stop_after_four=True)
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:save(path,protocol)
    check_sources()

def status(state,active=None,error=None):
    active=active or {};jobs=[]
    for c,s in JOBS:
        path=folder(c,s);last={}
        if (path/'events.jsonl').exists():
            for line in (path/'events.jsonl').read_text().splitlines():
                try:last=json.loads(line)
                except json.JSONDecodeError:pass
        done=read(path/'completed.json') if (path/'completed.json').exists() else None
        jobs.append(dict(code=c,seed=s,status='complete' if done else 'training' if (c,s) in active else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),last=done.get('last') if done else None,gpu=active.get((c,s))))
    save(OUT/'progress.json',dict(status=state,jobs=jobs,error=error,updated=time.time(),scope='Unchanged AQ three-seed replication on exploratory Dev837; no test access'))

def main():
    prepare();checks=read(OUT/'gpu-checks.json') if (OUT/'gpu-checks.json').exists() else []
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);pending=[j for j in JOBS if not (folder(*j)/'completed.json').exists()];active={}
        try:
            while pending or active:
                for key,(p,log,gpu) in list(active.items()):
                    if p.poll() is None:continue
                    log.close();del active[key]
                    if p.returncode:raise RuntimeError(str(key)+' failed')
                    check_sources()
                used={v[2] for v in active.values()}
                for gpu in GPUS:
                    if not pending or gpu in used:continue
                    state=gpu_state(gpu)
                    if state['processes'] or state['memory_mib']>1024 or state['utilization_percent']>5:continue
                    code,seed=pending.pop(0);check_sources();checks.append(state|dict(code=code,seed=seed));save(OUT/'gpu-checks.json',checks)
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
                    log=(ROOT/'logs'/f'aq-repeat-{code}-seed{seed}.log').open('a')
                    p=subprocess.Popen([sys.executable,'-u','-m','reproduction.textzoom.explore70.train','--policy','rank' if code=='AQ-Rank' else 'shuffle','--seed',str(seed),'--output',str(folder(code,seed))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    active[code,seed]=(p,log,gpu)
                status('training' if active else 'waiting',{k:v[2] for k,v in active.items()})
                if pending or active:time.sleep(5)
            check_sources();save(OUT/'gpu-release.json',[gpu_state(g) for g in GPUS]);status('trained')
        except Exception as e:status('failed',{k:v[2] for k,v in active.items()},str(e));raise

if __name__=='__main__':main()
