import concurrent.futures
import json
import subprocess
from reproduction.textzoom.two_routes.run import JOBS, ROOT, PY, run_command, save

PACKAGE = 'reproduction.textzoom.height_pool'
RESULTS = ROOT/'reproduction/results/textzoom/height-pool'
RUNS = ROOT/'reproduction/runs/textzoom-height-pool-20261118'
PLAN = [('position',42),('content',42),('content',43),('content',44)]


def execute(job, mode, seed):
    folder = RUNS/f'{mode}-seed{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    gpu = job['gpu']
    used, util = map(int,subprocess.check_output(['nvidia-smi', f'--id={gpu}',
        '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
    assert used<2048 and util<10, f'GPU{gpu} busy'
    log = ROOT/'logs'/f'height-pool-{mode}-{seed}.log'
    with log.with_suffix('.swan.log').open('w') as stream:
        monitor = subprocess.Popen([PY,'-m',PACKAGE+'.swan',str(folder)], cwd=ROOT, stdout=stream,stderr=subprocess.STDOUT)
        try:
            run_command(job,[PACKAGE+'.train','--method',mode,'--seed',str(seed),'--output',str(folder.relative_to(ROOT))],log)
        except Exception as error:
            save(folder/'failed.json',dict(error=str(error)))
            raise
        finally:
            monitor.wait(timeout=150)


if __name__ == '__main__':
    code = f'import json;from {PACKAGE}.train import source_hashes;print(json.dumps(source_hashes()))'
    hashes = json.loads(subprocess.check_output(['docker','exec',JOBS[1]['container'],'python','-c',code],cwd=ROOT,text=True))
    save(RESULTS/'protocol.json',dict(source_sha256=hashes,plan=PLAN,steps=3900,selection='Fixed Last Dev837',
         comparison='Content-conditioned RCTC query vs original pretrained LR baseline by seed; position-conditioned query as matched seed42 control.'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(execute, job, *arm) for job,arm in zip(JOBS,PLAN)]
        for future in futures:future.result()
