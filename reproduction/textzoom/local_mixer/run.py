"""Continue each replacement lane once its current model finished and released the GPU."""
import json
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
from reproduction.textzoom.two_routes.run import ROOT,JOBS,PY,save,run_command

PKG='reproduction.textzoom.local_mixer'
OUT=ROOT/'reproduction/results/textzoom/chain-parts/mixer'
RUNS=ROOT/'reproduction/runs/textzoom-chain-parts-20261118'

def lane(index, previous, method):
    job=JOBS[index]
    while not (RUNS/previous/'completed.json').exists():
        if (RUNS/previous/'failed.json').exists():raise RuntimeError(previous+' failed')
        time.sleep(10)
    while True:
        raw=subprocess.check_output(['nvidia-smi',f'--id={index}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        used,util=map(int,raw.strip().split(','))
        if used<2048 and util<10:break
        time.sleep(10)
    folder=RUNS/('mixer-'+method)
    folder.mkdir(exist_ok=False)
    log=ROOT/'logs'/f'chain-mixer-{method}.log'
    with log.with_suffix('.swan.log').open('w') as stream:
        monitor=subprocess.Popen([PY,'-m',PKG+'.swan',str(folder)],stdout=stream,stderr=subprocess.STDOUT)
        try:run_command(job,[PKG+'.train','--method',method,'--seed','42','--output',str(folder.relative_to(ROOT))],log)
        except Exception as e:save(folder/'failed.json',dict(error=str(e)));raise
        finally:monitor.wait(timeout=150)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    cmd=f'import json;from {PKG}.train import source_hashes;print(json.dumps(source_hashes()))'
    hashes=json.loads(subprocess.check_output(['docker','exec',JOBS[2]['container'],'python','-c',cmd],text=True))
    save(OUT/'protocol.json',dict(source_sha256=hashes,seed=42,steps=3900,selection='fixed Last Dev837',changed_site='stage0 block0 mixer[0]',control='same original grouped convolution with reset weights; historical pretrained model also reported',arms=['reset','inception']))
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(lane,*a) for a in [(2,'affine','reset'),(3,'dyt','inception')]]
        for j in jobs:j.result()
