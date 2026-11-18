"""Two concurrent SVTRv2 lanes with one structural change per training run."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from reproduction.textzoom.two_routes.run import JOBS, ROOT, PY, run_command, save

WAVES = [
    ('dual_gated_head','gated',[(0,42),(1,43),(0,44)]),
    ('warm_norm','dyt',[(2,42),(3,43),(2,44)]),
]

def run(job, package, slug, mode, seed):
    folder=ROOT/'reproduction/runs'/f'textzoom-{slug}-20261118'/f'{mode}-seed{seed}'
    folder.mkdir(parents=True,exist_ok=False)
    memory, utilization=map(int,subprocess.check_output(['nvidia-smi',f"--id={job['gpu']}",
         '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
    assert memory < 2048 and utilization < 10
    log=ROOT/'logs'/f'{slug}-{mode}-{seed}.log'
    with log.with_suffix('.swan.log').open('w') as stream:
        monitor=subprocess.Popen([PY,'-m',package+'.swan',str(folder)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        try:
            run_command(job,[package+'.train','--method',mode,'--seed',str(seed),'--output',str(folder.relative_to(ROOT))],log)
        except Exception as error:
            save(folder/'failed.json',dict(error=str(error)))
            raise
        finally:
            monitor.wait(timeout=150)

def lane(folder,mode,plan):
    package='reproduction.textzoom.'+folder
    slug=folder.replace('_','-')
    source=f'import json;from {package}.train import source_hashes;print(json.dumps(source_hashes()))'
    hashes=json.loads(subprocess.check_output(['docker','exec',JOBS[1]['container'],'python','-c',source],cwd=ROOT,text=True))
    save(ROOT/'reproduction/results/textzoom'/slug/'protocol.json',dict(source_sha256=hashes,plan=plan,steps=3900,
         selection='Dev837 fixed Last; one change; three matched seeds'))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(run,JOBS[plan[0][0]],package,slug,mode,plan[0][1])
        second=pool.submit(run,JOBS[plan[1][0]],package,slug,mode,plan[1][1])
        first.result()
        run(JOBS[plan[2][0]],package,slug,mode,plan[2][1])
        second.result()

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda plan:lane(*plan),WAVES))
