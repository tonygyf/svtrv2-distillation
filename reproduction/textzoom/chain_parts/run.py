import concurrent.futures
import json
import subprocess
from reproduction.textzoom.two_routes.run import JOBS, ROOT, PY, run_command, save

PKG = 'reproduction.textzoom.chain_parts'
OUT = ROOT/'reproduction/results/textzoom/chain-parts'


def train(job, task, method):
    folder = ROOT/'reproduction/runs/textzoom-chain-parts-20261118'/method
    folder.mkdir(parents=True, exist_ok=False)
    log = ROOT/'logs'/f'chain-parts-{method}.log'
    gpu = job['gpu']
    usage = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    mem, util = map(int, usage.strip().split(','))
    assert mem < 2048 and util < 10, f'GPU {gpu} busy'
    with log.with_suffix('.swan.log').open('w') as stream:
        monitor = subprocess.Popen([PY,'-m',PKG+'.swan',str(folder)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        try:
            run_command(job,[PKG+'.'+task,'--method',method,'--seed','42','--output',str(folder.relative_to(ROOT))],log)
            assert json.loads((folder/'completed.json').read_text())['global_step']==3900
        except Exception as error:
            save(folder/'failed.json',dict(error=str(error)))
            raise
        finally:
            monitor.wait(timeout=150)


if __name__=='__main__':
    plans=[('slots','midpoint'),('slots','learned'),('norm','affine'),('norm','dyt')]
    for task in ('slots','norm'):
        code=f'import json;from {PKG}.{task} import source_hashes;print(json.dumps(source_hashes()))'
        hashes=json.loads(subprocess.check_output(['docker','exec',JOBS[1]['container'],'python','-c',code],text=True))
        (OUT/task).mkdir(parents=True,exist_ok=True)
        save(OUT/task/'protocol.json',dict(source_sha256=hashes,plans=plans,seed=42,steps=3900,selection='Last Dev837',reference='retained SAFM+LSK+Reverse for slots; pretrained single-LR for norm'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(train,job,*plan) for job,plan in zip(JOBS,plans)]
        for f in concurrent.futures.as_completed(futures):
            f.result()
