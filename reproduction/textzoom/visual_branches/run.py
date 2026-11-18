"""Three isolated GPU lanes; retain GPU0 and every historical artifact."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reproduction/results/textzoom/visual-branches'
OLD=ROOT/'reproduction/runs/textzoom-visual-neck-20261117'
NEW=ROOT/'reproduction/runs/textzoom-visual-branches-20261117'
PY='/home/gyf/experiment_hub/venv/bin/python'
GPUS=['GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309','GPU-5900f330-83ab-510f-8948-89a73d5ec1a9','GPU-6f82ff51-8483-7893-bff5-45877eecf6c8']
JOBS=[('old','safm',43),('old','safm',44),('old','baseline',43),('old','plain',43),('old','baseline',44),('old','plain',44),
      ('new','freq',42),('new','fusion',42),('new','glyph',42),('new','glyph_aux',42)]


def save(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def execute(job,lane):
    kind,method,seed=job;folder=(OLD if kind=='old' else NEW)/f'{method}-seed{seed}'
    if (folder/'completed.json').exists():return dict(job=job,status='reused')
    container='svtrv2-structure-20261116' if lane<2 else 'svtrv2-structure-gpu3-20261117'
    for _ in range(480):
        raw=subprocess.check_output(['nvidia-smi',f'--id={GPUS[lane]}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        mem,util=map(int,raw.replace(' ','').strip().split(','))
        if mem<2048 and util<10:break
        time.sleep(15)
    else:return dict(job=job,status='busy_not_started')
    folder.mkdir(parents=True,exist_ok=True)
    module='reproduction.textzoom.visual_neck' if kind=='old' else 'reproduction.textzoom.visual_branches'
    command=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane if lane<2 else 0}','-e','OMP_NUM_THREADS=2',container,
        'python','-u','-m',module+'.train','--method',method,'--seed',str(seed),'--output',str(folder.relative_to(ROOT))]
    log=ROOT/'logs'/f'visual-branches-{kind}-{method}-s{seed}.log'
    save(folder/'extension-job.json',dict(command=command,physical_gpu_uuid=GPUS[lane],started=time.time(),override='User explicitly authorized exploratory follow-up after prior gate failed'))
    with log.open('a') as stream,log.with_suffix('.swan.log').open('a') as swan:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        monitor=subprocess.Popen([PY,'-m',module+'.swan',str(folder)],cwd=ROOT,stdout=swan,stderr=subprocess.STDOUT)
        code=process.wait()
        if code:save(folder/'failed.json',dict(returncode=code,log=str(log)))
        try:monitor.wait(timeout=30)
        except subprocess.TimeoutExpired:monitor.terminate()
    result=dict(job=job,status='completed' if code==0 else 'failed',returncode=code)
    save(folder/'extension-job-result.json',result);print(json.dumps(result),flush=True)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending=list(JOBS);active={};finished=[];free=[0,1,2]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            while pending or active:
                while pending and free:
                    job=pending[0]
                    if job[0]=='new' and not (OUT/'protocol.json').exists():break
                    lane=free.pop(0);pending.pop(0);active[pool.submit(execute,job,lane)]=(lane,job)
                save(OUT/'queue-status.json',dict(pid=os.getpid(),updated=time.time(),active=[dict(lane=x[0],job=x[1]) for x in active.values()],pending=pending,finished=finished))
                if not active:
                    if pending and time.time()-json.loads((OUT/'authorization.json').read_text())['unix_time']>7200:break
                    time.sleep(10);continue
                done,_=concurrent.futures.wait(active,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    lane,job=active.pop(future);result=future.result();finished.append(result);free.append(lane)
                    if result['status'] not in ('completed','reused'):pending=[]
        save(OUT/'queue-status.json',dict(status='complete' if len(finished)==len(JOBS) and all(r['status'] in ('completed','reused') for r in finished) else 'stopped',active=[],finished=finished))
        if len(finished)==len(JOBS):subprocess.run([PY,'-m','reproduction.textzoom.visual_branches.report'],cwd=ROOT,check=False)
        save(OUT/'gpu-release.json',dict(time=time.time(),training_processes_exited=True,reserved_gpu=0,used_gpus=[1,2,3]))

if __name__=='__main__':main()
