"""Use GPU0 for one matched dual LR ablation and conditional extra seeds."""
import json
import subprocess
import time
from reproduction.textzoom.two_routes.run import JOBS, ROOT, PY, run_command, save

PACKAGE = 'reproduction.textzoom.dual_lr_count'
OUT = ROOT/'reproduction/results/textzoom/dual-lr-count'
RUNS = ROOT/'reproduction/runs/textzoom-dual-lr-count-20261118'
DUAL_HR_TEST = ROOT/'reproduction/results/textzoom/dual-count-test/结果.md'
THRESHOLD_WORD = .005


def train(seed):
    folder = RUNS/f'count-seed{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    job = JOBS[0]
    for _ in range(180):
        used, util = map(int, subprocess.check_output(['nvidia-smi','--id=0',
            '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
        if used < 2048 and util < 10:
            break
        time.sleep(10)
    else:
        raise RuntimeError('GPU0 remained occupied')
    log = ROOT/'logs'/f'dual-lr-count-{seed}.log'
    with log.with_suffix('.swan.log').open('w') as stream:
        monitor = subprocess.Popen([PY,'-m',PACKAGE+'.swan',str(folder)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        try:
            run_command(job,[PACKAGE+'.train','--method','count','--seed',str(seed),'--output',str(folder.relative_to(ROOT))],log)
        except Exception as error:
            save(folder/'failed.json',dict(error=str(error)))
            raise
        finally:
            monitor.wait(timeout=150)
    result=json.loads((folder/'completed.json').read_text())
    assert result['global_step'] == 3900
    return result['last']


if __name__ == '__main__':
    code=f'import json;from {PACKAGE}.train import source_hashes;print(json.dumps(source_hashes()))'
    hashes=json.loads(subprocess.check_output(['docker','exec',JOBS[1]['container'],'python','-c',code],cwd=ROOT,text=True))
    save(OUT/'protocol.json',dict(source_sha256=hashes,seed=42,steps=3900,gpu=0,control='Domain-L same seed',
         promotion='seed42 Last Dev accuracy +0.5 pp or more and CER no worse; then seeds 43/44 after LR+HR Test'))
    result=train(42)
    baseline=ROOT/'reproduction/runs/textzoom-domain/Domain-L-seed42/completed.json'
    ref=json.loads(baseline.read_text())['last']
    passed=result['accuracy']-ref['accuracy']>=THRESHOLD_WORD and result['cer']<=ref['cer']
    save(OUT/'promotion.json',dict(passed=passed,candidate=result,control=ref))
    if passed:
        # Allow the previously scheduled four-GPU inference to use GPU0 first.
        for _ in range(180):
            if DUAL_HR_TEST.exists():
                break
            time.sleep(10)
        else:
            raise RuntimeError('The preceding Test4373 queue has not produced its report')
        for seed in (43,44):
            train(seed)
