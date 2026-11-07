"""Finite development factorial; rerun only one qualifying combination and its controls."""
import fcntl,json,statistics,subprocess,sys,time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save
from reproduction.textzoom.domain_transfer.train import code_for
OUT=ROOT/'reproduction/results/textzoom/domain-transfer';RUN=ROOT/'reproduction/runs/textzoom-domain'
CASES=[('none',True,False),('none',True,True),('lr',False,False),('hr',False,False),('lr',False,True),('hr',False,True),('lr',True,True),('hr',True,True)]

def run(case,seed):
    aux,aug,kd=case;code=code_for(*case);folder=RUN/f'{code}-seed{seed}'
    args=[sys.executable,'-u','-m','reproduction.textzoom.domain_transfer.train','--auxiliary',aux,'--seed',str(seed),'--output',str(folder)]
    if aug:args+=['--augment']
    if kd:args+=['--kd']
    with (ROOT/'logs'/f'domain-{code}-seed{seed}.log').open('a') as log:
        p=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        while p.poll() is None:status('training',code,seed);time.sleep(15)
    if p.returncode:raise RuntimeError(f'{code} seed{seed} failed; see logs/domain-{code}-seed{seed}.log')

def status(state,current=None,seed=None,error=None):
    jobs=[]
    for case,s in planned:
        code=code_for(*case);folder=RUN/f'{code}-seed{s}';events=[]
        if (folder/'events.jsonl').exists():
            for line in (folder/'events.jsonl').read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:pass
        vals=[e for e in events if e['event']=='validation'];done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        last=events[-1] if events else {}
        jobs.append(dict(code=code,seed=s,status='complete' if done else 'training' if (code,s)==(current,seed) else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),last=done['last'] if done else vals[-1]['metrics'] if vals else None,completion=done))
    refs=read(ROOT/'reproduction/results/textzoom/source-alignment/suite.json')
    references=[j for j in refs['jobs'] if j['code'] in ['Aligned-E1','Aligned-E3B']]
    save(OUT/'suite.json',dict(status=state,current=current,seed=seed,error=error,jobs=jobs,references=references,updated=time.time(),scope='development only; single seed screening followed by conditional paired replication; no test inference'))

def audit():
    reference={}
    for case,seed in planned:
        code=code_for(*case);folder=RUN/f'{code}-seed{seed}';d=read(folder/'completed.json')
        assert d['global_step']==3900 and d['exposures']==495660 and d['inference_parameters']==5128255
        assert d['student_updated'] and (not case[2] or d['teacher_unchanged'])
        rows=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()];ep=[x for x in rows if x['event']=='transfer_epoch'];assert len(ep)==30 and all(x['samples']==16522 for x in ep)
        # Auxiliary branches and KD must not alter sample order or synthetic input RNG.
        key=(seed,case[1]);hashes=[(x['sample_order_sha256'],x['augmented_input_sha256']) for x in ep]
        if key in reference:assert reference[key]==hashes
        else:reference[key]=hashes
    save(OUT/'completion-audit.json',dict(status='passed',runs=len(planned),same_data_within_augmentation_groups=True,test_inference=False))

def report():
    d=read(OUT/'suite.json');lines=['# 官方底座上的双分支对照','', '固定 Last 开发集结果；按种子匹配比较，不混合旧G/R/A/K协议。','', '|方法|种子|词准 %|CER %|','|---|---|---:|---:|']
    for j in d['references']+d['jobs']:
        if j['last']:lines.append(f"|{j['code']}|{j['seed']}|{100*j['last']['accuracy']:.3f}|{100*j['last']['cer']:.3f}|")
    lines+=['','H与L使用相同双前向和平均监督；H对L检验HR训练信号，HK对H检验KD增量，AHK对ALK检验带退化增强时HR分支增量。单视图与双视图不是相同计算预算。','所有筛选来自已复用开发集，不是独立泛化证据；不保证有组合通过预设门槛。']
    (OUT/'结果.md').write_text('\n'.join(lines)+'\n')

planned=[(case,42) for case in CASES]
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            assert read(OUT/'preflight.json')['status']=='passed'
            for case,seed in list(planned):run(case,seed)
            # Predeclared development screen: both metrics beat paired E1, CER by >=0.3pp.
            base=read(ROOT/'reproduction/runs/textzoom-aligned/Aligned-E1-seed42/completed.json')['last'];candidates=[]
            for case in CASES:
                if not case[2]:continue
                metric=read(RUN/f'{code_for(*case)}-seed42/completed.json')['last']
                if metric['accuracy']>base['accuracy'] and metric['cer']<=base['cer']-.003:candidates.append((metric['cer'],case))
            if candidates:
                winner=min(candidates)[1];aux,aug,kd=winner
                controls=[winner,(aux,aug,False)]+([('lr',aug,kd)] if aux=='hr' else [])
                # Include a missing seed42 control before replication.
                for case in dict.fromkeys(controls):
                    if (case,42) not in planned:planned.append((case,42));run(case,42)
                for seed in [43,44]:
                    for case in dict.fromkeys(controls):planned.append((case,seed));run(case,seed)
                save(OUT/'selection.json',dict(winner=code_for(*winner),criterion='seed42 CER improvement >=0.3pp and word accuracy higher than same-seed E1; exploratory selection',controls=[code_for(*c) for c in dict.fromkeys(controls)]))
            else:save(OUT/'selection.json',dict(winner=None,reason='No KD combination passes predeclared development screen; no automatic further tuning'))
            audit();status('complete');report()
        except Exception as e:status('failed',error=str(e));raise
if __name__=='__main__':main()
