"""Finite paired alignment audit: 12 Tiny-teacher comparisons, then 6 Base-teacher controls."""
import fcntl,json,statistics,subprocess,sys,time
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save
from reproduction.textzoom.aligned.train import code_for
OUT=ROOT/'reproduction/results/textzoom/source-alignment';RUN=ROOT/'reproduction/runs/textzoom-aligned'

def matrix():
    for seed in [42,43,44]:
        for policy in ['supervised','e3b','capped','adaptive']:yield policy,'tiny',seed
    for seed in [42,43,44]:
        for policy in ['e3b','capped']:yield policy,'base',seed

def execute(policy,teacher,seed,diagnostic=None,active=False):
    code=code_for(policy,teacher);folder=RUN/('diagnostics/'+diagnostic if diagnostic else f'{code}-seed{seed}')
    args=[sys.executable,'-u','-m','reproduction.textzoom.aligned.train','--policy',policy,'--teacher',teacher,'--seed',str(seed),'--output',str(folder)]
    if diagnostic:args+=['--smoke-steps','3']
    if active:args+=['--active-smoke']
    with (ROOT/'logs'/f'aligned-{folder.name}.log').open('a') as log:
        child=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        while child.poll() is None:
            if not diagnostic:status('training',code,seed)
            time.sleep(5 if diagnostic else 15)
    if child.returncode:raise RuntimeError(f'{code} seed{seed} exited {child.returncode}: logs/aligned-{folder.name}.log')
    return folder

def preflight():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_aligned_components','-v'],check=True)
    reference=None;proof=[]
    for policy in ['supervised','capped','adaptive']:
        f=execute(policy,'tiny',42,diagnostic='warmup-'+policy)
        s=torch.load(f/'last.pth',map_location='cpu',weights_only=False)['state_dict']
        if reference is None:reference=s
        else:assert all(torch.equal(v,reference[k]) for k,v in s.items()),f'{policy} warmup differs'
        proof.append(dict(policy=policy,warmup_equals_supervised=True))
    for policy,teacher in [('e3b','tiny'),('capped','tiny'),('adaptive','tiny'),('e3b','base')]:
        f=execute(policy,teacher,42,diagnostic=f'active-{policy}-{teacher}',active=policy in ['capped','adaptive'])
        rows=[json.loads(x) for x in (f/'events.jsonl').read_text().splitlines()];steps=[x for x in rows if x['event']=='train']
        assert len(steps)==3 and all(x['kd_loss']>0 and x['effective_kd_scale']>0 for x in steps)
        proof.append(dict(policy=policy,teacher=teacher,active_KD=True))
    save(OUT/'preflight.json',dict(status='passed',unit_tests=3,checks=proof,scope='three-step diagnostics only, no test inference'))

def status(state,current=None,seed=None,error=None):
    jobs=[];aggregate=[]
    for policy,teacher,s in matrix():
        code=code_for(policy,teacher);folder=RUN/f'{code}-seed{s}';events=[]
        path=folder/'events.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
        done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        vals=[x for x in events if x['event']=='validation'];last=events[-1] if events else {}
        jobs.append(dict(code=code,seed=s,teacher=teacher,policy=policy,status='complete' if done else 'training' if (current,seed)==(code,s) else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),last=vals[-1]['metrics'] if vals else None,best=max(vals,key=lambda r:r['metrics']['accuracy']) if vals else None,completion=done))
    for code in dict.fromkeys(j['code'] for j in jobs):
        done=[j for j in jobs if j['code']==code and j['completion']];row=dict(code=code,n=len(done),seeds=[j['seed'] for j in done])
        for key in ['accuracy','cer']:
            xs=[100*j['last'][key] for j in done];row[key+'_mean']=statistics.mean(xs) if xs else None;row[key+'_std']=statistics.stdev(xs) if len(xs)>1 else None
        aggregate.append(row)
    save(OUT/'suite.json',dict(status=state,current=current,seed=seed,error=error,jobs=jobs,aggregate=aggregate,updated=time.time(),target_word_percent=76.069295,scope='development only; restored official components, inference Tiny, paired seeds'))

def final_audit():
    data=read(OUT/'suite.json');assert all(j['completion'] for j in data['jobs']);evidence=[]
    for seed in [42,43,44]:
        selected=[j for j in data['jobs'] if j['seed']==seed];reference=None
        for j in selected:
            folder=RUN/f"{j['code']}-seed{seed}";rows=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()];epochs=[r for r in rows if r['event']=='transfer_epoch']
            assert len(epochs)==30 and all(r['samples']==16522 for r in epochs)
            done=j['completion'];assert done['global_step']==3900 and done['exposures']==495660
            hashes=[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in epochs]
            if reference is None:reference=hashes
            else:assert hashes==reference,'Paired methods saw different data or augmentation'
        bycode={j['code']:j for j in selected}
        for code in ['Aligned-Cap','Aligned-Full','Aligned-Cap-BaseT']:
            assert bycode[code]['completion']['warmup_hash']==bycode['Aligned-E1']['completion']['warmup_hash'],'Five-epoch warmup mismatch'
        evidence.append(dict(seed=seed,data_and_augmentation_identical=True,five_epoch_warmup_equal=True))
    save(OUT/'completion-audit.json',dict(status='passed',checks=evidence,runs=18,test_inference=False))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            status('checking')
            if not (OUT/'preflight.json').exists():preflight()
            for policy,teacher,seed in matrix():
                code=code_for(policy,teacher);status('training',code,seed);execute(policy,teacher,seed)
            status('auditing');final_audit();status('complete')
        except Exception as e:status('failed',error=str(e));raise
if __name__=='__main__':main()
