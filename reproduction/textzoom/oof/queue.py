"""Dispatch five train-only calibrations and all 15 fold/arm jobs over the four cards."""
import concurrent.futures
import json
import queue
import subprocess
from reproduction.textzoom.two_routes.run import JOBS, ROOT, run_command, save

OUT=ROOT/'reproduction/results/textzoom/oof-20261118'
RUNS=ROOT/'reproduction/runs/textzoom-oof-20261118'
PACKAGE='reproduction.textzoom.oof'
ARMS=('original','reverse','tiny')
SEEDS=(42,43,44,123,2024)


def command(job,parts,log):
    run_command(job,[PACKAGE+'.'+parts[0],*parts[1:]],ROOT/'logs'/log)


def worker(job, tasks):
    failures=[]
    while True:
        try:
            item=tasks.get_nowait()
        except queue.Empty:
            return failures
        try:
            execute(job,*item)
        except Exception as error:
            failures.append([item,str(error)])


def execute(job,task,fold):
    if task=='calibrate':
        if not (OUT/f'mr-fold{fold}.json').exists():
            command(job,['calibrate','--fold',str(fold)],f'oof-calibrate-{fold}.log')
        return
    folder=RUNS/f'fold{fold}-{task}'
    if (folder/'completed.json').exists():
        return
    command(job,['train','--course','reverse','--teacher','tiny' if task=='tiny' else 'none',
            '--fold',str(fold),'--seed',str(SEEDS[fold]),'--arm',task,'--output',str(folder.relative_to(ROOT))],
            f'oof-fold{fold}-{task}.log')


def dispatch(items):
    tasks=queue.Queue()
    for task in items:
        tasks.put(task)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        reports=list(pool.map(lambda job:worker(job,tasks),JOBS))
    return [failure for report in reports for failure in report]


def main():
    import hashlib
    def sha(path):
        with path.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()
    protocol=OUT/'protocol.json'
    hashes={str(path.relative_to(ROOT)):sha(path) for path in sorted((ROOT/'reproduction/textzoom/oof').glob('*.py'))}
    plan=dict(folds_sha256=sha(OUT/'folds.json'),source_sha256=hashes,arms=ARMS,seeds=SEEDS,epochs=30,
         budget='full 30 epochs; matched 128-image logical batches within each fold; one branch for original and two for Reverse',
         holdout='one final evaluation per prediction; official Test excluded',
         decision='tiny vs reverse: word 95% lower bound >0 and CER delta <=0; otherwise reverse only if same rule vs original; otherwise original',
         grouping='5 folds; grouped bootstrap within fold; no scene IDs')
    if protocol.exists():
        assert json.loads(protocol.read_text())==json.loads(json.dumps(plan))
    else:
        save(protocol,plan)
    for job in JOBS:
        raw=subprocess.check_output(['nvidia-smi',f"--id={job['gpu']}",
            '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        memory,utilization=map(int,raw.strip().split(','))
        assert memory<2048 and utilization<10, f"GPU {job['gpu']} occupied"
    failures=dispatch([('calibrate',fold) for fold in range(5)])
    if failures:
        save(OUT/'failures.json',failures)
        raise RuntimeError(failures)
    def smoke(job,arm):
        command(job,['train','--course','reverse','--teacher','tiny' if arm=='tiny' else 'none',
                 '--fold','0','--seed','42','--arm',arm,'--smoke-steps','3','--output',
                 f'reproduction/diagnostics/oof-20261118/{arm}'],f'oof-smoke-{arm}.log')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        checks=[pool.submit(smoke,job,arm) for job,arm in zip(JOBS,ARMS)]
        for check in checks:
            check.result()
    failures=dispatch([(arm,fold) for fold in range(5) for arm in ARMS])
    if failures:
        save(OUT/'failures.json',failures)
        raise RuntimeError(failures)
    command(JOBS[0],['report'],'oof-summary.log')


if __name__=='__main__':
    main()
