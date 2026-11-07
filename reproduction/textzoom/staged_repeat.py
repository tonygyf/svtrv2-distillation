"""Repeat only seeds43/44 through the unchanged StageAux training entry."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/results/textzoom/staged-aux-repeat'
RUN=ROOT/'reproduction/runs/textzoom-staged-aux'
GPU='GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309'
JOBS=[(code,seed) for seed in [43,44] for code in ['StageAux-S1','StageAux-S2']]

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def gpu_state():
    p=subprocess.run(['nvidia-smi','--id='+GPU,'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    m=subprocess.run(['nvidia-smi','--id='+GPU,'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
    memory,util=[int(x.strip()) for x in m.stdout.strip().split(',')]
    return dict(uuid=GPU,processes=p.stdout.strip(),memory_mib=memory,utilization_percent=util,time=time.time())
def guard():
    frozen=read(OUT/'source-lock.json')
    for section in ['sources','protected_artifacts']:
        for path,h in frozen[section].items():assert sha(ROOT/path)==h,'Immutable file changed: '+path

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'source-lock.json').exists():guard();return
    sources=read(ROOT/'reproduction/results/textzoom/source-alignment/locked-sources.json')['files'].copy();artifacts={}
    for code in ['StageAux-S1','StageAux-S2']:
        folder=RUN/f'{code}-seed42';cfg=read(folder/'config.json');assert read(folder/'completed.json')['global_step']==3900
        sources.update(cfg['source_sha256'])
        for name in ['config.json','events.jsonl','completed.json','last.pth','best.pth','last-dev-predictions.jsonl','best-dev-predictions.jsonl']:
            p=folder/name;artifacts[str(p.relative_to(ROOT))]=sha(p)
    for relative in ['reproduction/results/textzoom/staged-aux/mr-calibration.json','reproduction/results/textzoom/data-audit.json','weights/tiny/best.pth','weights/tiny/config.yml','weights/base/best.pth','weights/base/config.yml','data/TextZoom/train1/data.mdb','data/TextZoom/train2/data.mdb']:
        artifacts[relative]=sha(ROOT/relative)
    assert all(sha(ROOT/p)==h for p,h in sources.items())
    save(OUT/'source-lock.json',dict(training_commit='45e6659',repository_commit=subprocess.check_output(['git','-c','safe.directory='+str(ROOT),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),sources=sources,protected_artifacts=artifacts,scope='historical training modules and seed42/checkpoint/data contents are immutable; repeat runner/audit/UI are separate'))
    save(OUT/'protocol.json',dict(jobs=[dict(code=c,seed=s) for c,s in JOBS],reuse_seed42=True,epochs=30,steps=3900,primary='fixed Last development CER; word accuracy reported jointly',auxiliary='Best selected only by earliest strict maximum development word accuracy',no_test_inference=True,no_tuning=True,gpu_uuid=GPU,comparisons=['S1 vs H','S2 vs S1','S2 vs HK','S1 vs E1','S2 vs E1'],decision_rule='Exploratory recommendation to test course order only if S1 vs H mean CER improvement >=0.3pp, all3 seeds improve CER, and mean word accuracy does not decline. Retain KD for that follow-up only if S2 vs S1 meets the same rule. Other outcomes are reported as tradeoffs/insufficient evidence; no new experiment auto-starts.',limits='Same837 development images across3 seeds, not2511 independent samples; reused development and no scene clusters limit inference.'))
    guard()

def refresh(state,current=None,error=None):
    jobs=[]
    for code,seed in JOBS:
        folder=RUN/f'{code}-seed{seed}';events=[]
        if (folder/'events.jsonl').exists():
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
        last=events[-1] if events else {};done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        jobs.append(dict(code=code,seed=seed,status='complete' if done else 'training' if current==(code,seed) else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),phase=last.get('phase'),last=done['last'] if done else None))
    save(OUT/'progress.json',dict(status=state,current=dict(code=current[0],seed=current[1]) if current else None,jobs=jobs,error=error,updated=time.time()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args();prepare()
    if a.prepare:return
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);checks=[]
        try:
            guard();refresh('checking')
            cpu_env=os.environ.copy();cpu_env['CUDA_VISIBLE_DEVICES']=''
            subprocess.run([sys.executable,'-m','reproduction.textzoom.staged_repeat_audit','--data'],cwd=ROOT,env=cpu_env,check=True)
            for code,seed in JOBS:
                guard();folder=RUN/f'{code}-seed{seed}'
                if not (folder/'completed.json').exists():
                    state=gpu_state();checks.append(state);save(OUT/'gpu-checks.json',checks)
                    if state['processes'] or state['memory_mib']>1024 or state['utilization_percent']>5:raise RuntimeError('GPU1 is occupied; no training started: '+str(state))
                    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=GPU;env['OMP_NUM_THREADS']='2'
                    args=[sys.executable,'-u','-m','reproduction.textzoom.staged_aux.train','--course','staged','--seed',str(seed),'--output',str(folder)]
                    if code=='StageAux-S2':args+=['--kd']
                    with (ROOT/'logs'/f'staged-repeat-{code}-seed{seed}.log').open('a') as log:
                        process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                        while process.poll() is None:refresh('training',(code,seed));time.sleep(10)
                    if process.returncode:raise RuntimeError(f'{code} seed{seed} failed; inspect its separate log')
                subprocess.run([sys.executable,'-m','reproduction.textzoom.staged_repeat_audit','--code',code,'--seed',str(seed)],cwd=ROOT,env=cpu_env,check=True)
                guard();refresh('auditing')
            for code in ['StageAux-S1','StageAux-S2']:
                subprocess.run([sys.executable,'-m','reproduction.textzoom.staged_repeat_audit','--code',code,'--seed','42'],cwd=ROOT,env=cpu_env,check=True)
            guard();subprocess.run([sys.executable,'-m','reproduction.textzoom.staged_repeat_analysis'],cwd=ROOT,env=cpu_env,check=True)
            release=gpu_state();assert not release['processes'],'GPU1 process remains after child exits';save(OUT/'gpu-release.json',release);guard();refresh('complete')
        except Exception as e:refresh('failed',error=str(e));raise
if __name__=='__main__':main()
