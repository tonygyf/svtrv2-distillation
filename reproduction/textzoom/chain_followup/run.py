"""Promote a fixed-Last candidate only if it matches both seed42 references."""
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from reproduction.textzoom.two_routes.run import JOBS, ROOT, PY, save, run_command

RUNS=ROOT/'reproduction/runs'
CURRENT=RUNS/'textzoom-chain-parts-20261118'
STATUS=ROOT/'reproduction/results/textzoom/chain-parts'
PLANS=[
    ('slots','learned','midpoint','textzoom-fused-necks-20261117/safm_lsk-seed42','chain_parts.slots','chain_parts.swan',(0,1)),
    ('mixer','mixer-inception','mixer-reset','textzoom-visual-neck-20261117/baseline-seed42','local_mixer.train','local_mixer.swan',(2,3)),
]

def repeat(gpu, seed, candidate, train_module, swan_module):
    folder=CURRENT/f'{candidate}-seed{seed}'
    while True:
        raw=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        used,util=map(int,raw.strip().split(','))
        if used<2048 and util<10:break
        time.sleep(10)
    folder.mkdir(exist_ok=False)
    stem=ROOT/'logs'/f'chain-followup-{candidate}-{seed}'
    with stem.with_suffix('.swan.log').open('w') as stream:
        monitor=subprocess.Popen([PY,'-m','reproduction.textzoom.'+swan_module,str(folder)],stdout=stream,stderr=subprocess.STDOUT)
        try:
            run_command(JOBS[gpu],['reproduction.textzoom.'+train_module,'--method',candidate.removeprefix('mixer-'),'--output',str(folder.relative_to(ROOT)),'--seed',str(seed)],stem.with_suffix('.log'))
        except Exception as e:save(folder/'failed.json',dict(error=str(e)));raise
        finally:monitor.wait(timeout=150)

def route(plan):
    task,candidate,control,base,trainer,monitor,gpus=plan
    dirs=[CURRENT/candidate,CURRENT/control,RUNS/base]
    target=STATUS/task/'promotion.json'
    save(target,dict(state='awaiting_seed42',candidate=candidate,control=control,reference=base,rule='word accuracy >= both references and CER <= both references; fixed Last; then seeds 43 and 44'))
    while not all((d/'completed.json').exists() for d in dirs):
        if any((d/'failed.json').exists() for d in dirs):raise RuntimeError('screen failed')
        time.sleep(15)
    metrics=[json.loads((d/'completed.json').read_text())['last'] for d in dirs]
    passed=all(metrics[0]['accuracy']>=m['accuracy'] and metrics[0]['cer']<=m['cer'] for m in metrics[1:])
    result=dict(candidate=candidate,control=control,reference=base,seed42=metrics,passed=passed)
    save(target,dict(**result,state='confirming' if passed else 'closed'))
    if passed:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(repeat,g,s,candidate,trainer,monitor) for g,s in zip(gpus,[43,44])]
            for job in jobs:job.result()
        save(target,dict(**result,state='confirmed_runs_complete'))

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(route,PLANS))
