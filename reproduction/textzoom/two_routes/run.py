"""Four fixed seed42 runs; no automatic variants, search, or repeat expansion."""
import concurrent.futures,fcntl,json,os,subprocess,tarfile,time
from pathlib import Path
from reproduction.textzoom.fused_necks.run import ROOT,PY,save
OUT=ROOT/'reproduction/results/textzoom/two-routes-next'
JOBS=[dict(route='boundary_next',method='control',gpu=0,container='svtrv2-early-gpu0-20261117',device=0),
      dict(route='boundary_next',method='boundary',gpu=1,container='svtrv2-structure-20261116',device=0),
      dict(route='warm_replace',method='reset',gpu=2,container='svtrv2-structure-20261116',device=1),
      dict(route='warm_replace',method='convglu',gpu=3,container='svtrv2-structure-gpu3-20261117',device=0)]


def folder_for(job,smoke=False):
    root=ROOT/'reproduction'/('diagnostics' if smoke else 'runs')/f"textzoom-{job['route'].replace('_','-')}-20261118"
    return root/f"{job['method']}-seed42"


def run_command(job,cmd,log):
    full=['docker','exec','--user','1001:1001','-e',f"CUDA_VISIBLE_DEVICES={job['device']}",'-e','OMP_NUM_THREADS=2','-e','USER=gyf','-e','LOGNAME=gyf',job['container'],'python','-u','-m']+cmd
    with log.open('a') as stream:
        process=subprocess.Popen(full,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        code=process.wait()
    if code:raise RuntimeError(f'{cmd[0]} exited {code}; see {log}')


def execute(job):
    gpu=job['gpu'];module='reproduction.textzoom.'+job['route'];folder=folder_for(job)
    if (folder/'completed.json').exists():return dict(**job,status='reused')
    values=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    memory,util=map(int,values.replace(' ','').strip().split(','))
    assert memory<2048 and util<10,f'GPU{gpu} busy; no job started'
    folder.mkdir(parents=True,exist_ok=True)
    prefix=f"two-routes-{job['route']}-{job['method']}"
    save(folder/'job.json',dict(**job,seed=42,started=time.time(),pid=os.getpid(),protocol=str(OUT/'protocol.json')))
    extra=[]
    if job['route']=='warm_replace':
        init=folder/'initialization'
        if not (init/'prewarm.pth').exists():
            run_command(job,[module+'.warmup','--method',job['method'],'--seed','42','--output',str(init.relative_to(ROOT))],ROOT/'logs'/f'{prefix}-prewarm.log')
        extra=['--prewarm',str((init/'prewarm.pth').relative_to(ROOT))]
    smoke=folder_for(job,True)
    run_command(job,[module+'.train','--method',job['method'],'--seed','42','--output',str(smoke.relative_to(ROOT)),'--smoke-steps','3']+extra,ROOT/'logs'/f'{prefix}-smoke.log')
    check=json.loads((smoke/'completed.json').read_text());assert check['global_step']==3 and check['student_updated']
    save(folder/'preflight.json',dict(passed=True,steps=3,finished=time.time()))
    log=ROOT/'logs'/f'{prefix}.log'
    with log.with_suffix('.swan.log').open('a') as swan:
        monitor=subprocess.Popen([PY,'-m',module+'.swan',str(folder)],cwd=ROOT,stdout=swan,stderr=subprocess.STDOUT)
        try:
            run_command(job,[module+'.train','--method',job['method'],'--seed','42','--output',str(folder.relative_to(ROOT))]+extra,log)
        except Exception as error:
            save(folder/'failed.json',dict(error=repr(error)));raise
        finally:
            try:monitor.wait(timeout=20)
            except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
    completed=json.loads((folder/'completed.json').read_text());assert completed['global_step']==3900 and not completed['smoke']
    return dict(**job,status='complete',finished=time.time())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={}
        for route,key in [('boundary_next','boundary_source_sha256'),('warm_replace','warm_source_sha256')]:
            code=f'import json;from reproduction.textzoom.{route}.train import source_hashes;print(json.dumps(source_hashes()))'
            hashes[key]=json.loads(subprocess.check_output(['docker','exec','svtrv2-structure-20261116','python','-c',code],cwd=ROOT,text=True))
        save(OUT/'protocol.json',dict(**hashes,created=time.time(),jobs=JOBS,seeds=[42],epochs=30,steps=3900,used_gpus=[0,1,2,3],
            scope='fixed Last Dev837 exploration; no Test/ESTR; no automatic variants or extra seeds',
            main_comparison='boundary vs same synthetic images and supervised compute; compare both vs retained SAFM+LSK+Reverse',
            replacement_comparison='ConvGLU vs reset-original after matched 300-step train-only output fitting; compare vs original pretrained and cold trials; extra initialization budget disclosed'))
        with tarfile.open(OUT/'source-bundle.tar.gz','w:gz') as archive:
            files=set().union(*(set(v) for v in hashes.values()))
            files.update(str(p.relative_to(ROOT)) for p in Path(__file__).parent.glob('*.py'))
            for path in sorted(files):archive.add(ROOT/path,arcname=path)
        save(OUT/'queue-status.json',dict(status='preflight_and_training',pid=os.getpid(),jobs=JOBS,finished=[],updated=time.time()))
        finished=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            active={pool.submit(execute,j):j for j in JOBS}
            for f in concurrent.futures.as_completed(active):
                job=active[f]
                try:finished.append(f.result())
                except Exception as error:
                    save(folder_for(job)/'failed.json',dict(error=repr(error)));finished.append(dict(**job,status='failed',error=repr(error)))
                save(OUT/'queue-status.json',dict(status='training',pid=os.getpid(),jobs=JOBS,finished=finished,updated=time.time()))
        complete=all(x['status'] in ('complete','reused') for x in finished)
        save(OUT/'queue-status.json',dict(status='complete' if complete else 'stopped',jobs=JOBS,finished=finished,updated=time.time()))
        if complete:
            result=subprocess.run([PY,'-m','reproduction.textzoom.two_routes.report'],cwd=ROOT)
            save(OUT/'report-status.json',dict(returncode=result.returncode))
        save(OUT/'gpu-release.json',dict(used_gpus=[0,1,2,3],training_processes_exited=True,time=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as error:save(OUT/'queue-status.json',dict(status='failed',error=repr(error)));raise
