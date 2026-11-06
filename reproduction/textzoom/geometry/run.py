"""Single-GPU, locked, finite geometry/restoration factorial; no test evaluation."""
import fcntl,itertools,json,subprocess,sys,time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import save,read
OUT=ROOT/'reproduction/results/textzoom/geometry'
RUNS=ROOT/'reproduction/runs/textzoom-geometry'

def matrix():
    yield 'GR-Fixed',['--shape','fixed']
    for r,a,k in itertools.product([False,True],repeat=3):
        flags=[flag for flag,v in [('--restore',r),('--augment',a),('--kd',k)] if v]
        code='GR-'+''.join(key for key,v in [('R',r),('A',a),('K',k)] if v)
        yield code if code!='GR-' else 'GR-Geometry',flags

def summary(status,current=None,error=None):
    jobs=[]
    for code,flags in matrix():
        folder=RUNS/f'{code}-seed42';events=[]
        if (folder/'events.jsonl').exists():
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
        vals=[r for r in events if r['event']=='validation'];done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        jobs.append(dict(code=code,seed=42,flags=flags,status='complete' if done else 'training' if code==current else 'pending',epoch=vals[-1]['epoch'] if vals else 0,last=vals[-1]['metrics'] if vals else None,best=max(vals,key=lambda r:r['metrics']['accuracy']) if vals else None,completion=done))
    save(OUT/'suite.json',dict(status=status,current=current,error=error,jobs=jobs,updated=time.time(),target_word_percent=76.069295,scope='single-seed exploratory dev factorial; not independent evidence'))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for code,flags in matrix():
            summary('training',code)
            args=[sys.executable,'-u','-m','reproduction.textzoom.geometry.train',*flags,'--output',str((RUNS/f'{code}-seed42').relative_to(ROOT))]
            with (ROOT/f'logs/geometry-{code}-seed42.log').open('a') as log:
                process=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                while process.poll() is None:
                    summary('training',code);time.sleep(15)
            if process.returncode:
                summary('failed',code,f'exit {process.returncode}; see logs/geometry-{code}-seed42.log');raise SystemExit(process.returncode)
        summary('complete')
if __name__=='__main__':main()
