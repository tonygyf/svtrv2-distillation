"""Only start the two next replacements after the running tests release their GPUs."""
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from reproduction.analysis.parts_queue import JOBS, ROOT, run, run_command, save

PACKAGE='reproduction.textzoom.warm_mixing'
OUT=ROOT/'reproduction/results/textzoom/warm-mixing'
DEPS=[ROOT/'reproduction/results/textzoom'/f'{name}-test'/'结果.md' for name in ('warm-norm','dual-gated-head')]
if __name__=='__main__':
    save(OUT/'schedule.json',dict(seeds=[42],separate_single_point_runs=['convglu','inception'],
         after=['warm-norm-test','dual-gated-head-test'],state='queued'))
    for _ in range(420):
        if all(p.exists() for p in DEPS):
            break
        time.sleep(10)
    else:
        raise RuntimeError('preceding tests did not finish')
    source=f'import json;from {PACKAGE}.train import source_hashes;print(json.dumps(source_hashes()))'
    hashes=json.loads(subprocess.check_output(['docker','exec',JOBS[1]['container'],'python','-c',source],cwd=ROOT,text=True))
    save(OUT/'protocol.json',dict(source_sha256=hashes,seed=42,steps=3900,
         selection='fixed Last Dev837; identical original baseline; two separate function replacements'))
    def launch(gpu,mode):
        run_command(JOBS[gpu],[PACKAGE+'.train','--method',mode,'--seed','42','--smoke-steps','3',
            '--output','reproduction/diagnostics/warm-mixing-'+mode],ROOT/'logs'/f'warm-mix-{mode}-smoke.log')
        run(JOBS[gpu],PACKAGE,'warm-mixing',mode,42)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(launch,gpu,mode) for gpu,mode in ((0,'convglu'),(2,'inception'))]
        for j in jobs:j.result()
