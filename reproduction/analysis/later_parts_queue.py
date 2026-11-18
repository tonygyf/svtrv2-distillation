"""Evaluate each replacement at initialization, then fine-tune it alone."""
import concurrent.futures
import json
import subprocess
from reproduction.analysis.parts_queue import JOBS, ROOT, run, run_command, save

PLAN=[('width_mixer','strip',[(0,42),(1,43),(0,44)]),
      ('late_dyt','dyt',[(2,42),(3,43),(2,44)])]


def lane(folder,mode,plan):
    package='reproduction.textzoom.'+folder
    slug=folder.replace('_','-')
    code=f'import json;from {package}.train import source_hashes;print(json.dumps(source_hashes()))'
    hashes=json.loads(subprocess.check_output(['docker','exec',JOBS[1]['container'],'python','-c',code],cwd=ROOT,text=True))
    save(ROOT/'reproduction/results/textzoom'/slug/'protocol.json',
         dict(source_sha256=hashes,plan=plan,steps=3900,selection='fixed Last / matched single-LR baseline'))
    run_command(JOBS[plan[0][0]],['reproduction.analysis.later_parts_cold',folder],
                ROOT/'logs'/f'{slug}-cold.log')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(run,JOBS[plan[0][0]],package,slug,mode,plan[0][1])
        second=pool.submit(run,JOBS[plan[1][0]],package,slug,mode,plan[1][1])
        first.result()
        run(JOBS[plan[2][0]],package,slug,mode,plan[2][1])
        second.result()


if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda p:lane(*p),PLAN))
