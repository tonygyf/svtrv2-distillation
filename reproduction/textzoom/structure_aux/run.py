"""Detached two-GPU queue, frozen protocol, per-job failures and final report."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reproduction/results/textzoom/structure-aux'
RUNS=ROOT/'reproduction/runs/textzoom-structure-20261116'
CONTAINER='svtrv2-structure-20261116'
HUBPY='/home/gyf/experiment_hub/venv/bin/python'
GPUS=['GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309','GPU-5900f330-83ab-510f-8948-89a73d5ec1a9']
JOBS=[(m,s) for s in (42,43,44) for m in ('baseline','edge')]+[('dctc',s) for s in (42,43,44)]


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def available(uuid):
    raw=subprocess.check_output(['nvidia-smi',f'--id={uuid}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    mem,util=[int(x.strip()) for x in raw.split(',')]
    return mem<2048 and util<10


def execute(job,lane):
    method,seed=job;folder=RUNS/f'{method}-seed{seed}'
    if (folder/'completed.json').exists():return dict(method=method,seed=seed,status='reused')
    folder.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+7200
    while not available(GPUS[lane]):
        if time.monotonic()>deadline:return dict(method=method,seed=seed,status='GPU busy, not started')
        time.sleep(15)
    args=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane}','-e','OMP_NUM_THREADS=2',CONTAINER,
          'python','-u','-m','reproduction.textzoom.structure_aux.train','--method',method,'--seed',str(seed),
          '--output',str(folder.relative_to(ROOT))]
    log=ROOT/'logs'/f'structure-{method}-seed{seed}.log'
    started=time.time();save(folder/'job.json',dict(command=args,physical_gpu_uuid=GPUS[lane],started=started))
    with log.open('a') as stream:
        process=subprocess.Popen(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        # SwanLab uses the host CPU environment; never installs SDK in training runtime.
        swanlog=log.with_suffix('.swan.log')
        with swanlog.open('a') as sstream:
            sidecar=subprocess.Popen([HUBPY,'-u','-m','reproduction.textzoom.structure_aux.swan',str(folder)],cwd=ROOT,stdout=sstream,stderr=subprocess.STDOUT)
            code=process.wait()
            if code:
                save(folder/'failed.json',dict(returncode=code,log=str(log),time=time.time()))
            try:sidecar.wait(timeout=30)
            except subprocess.TimeoutExpired:sidecar.terminate()
    row=dict(method=method,seed=seed,status='completed' if code==0 else 'failed',returncode=code,elapsed_seconds=time.time()-started,log=str(log))
    save(folder/'job-result.json',row)
    print(json.dumps(row),flush=True)
    return row


def summarize():
    return subprocess.run([HUBPY,'-m','reproduction.textzoom.structure_aux.analyze'],cwd=ROOT).returncode


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=json.loads((OUT/'protocol.json').read_text())
        for rel,value in protocol['source_sha256'].items():
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==value,rel
        active={};pending=list(JOBS);finished=[];begin=time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            free=[0,1]
            while pending or active:
                while pending and free:
                    lane=free.pop(0);job=pending.pop(0);future=pool.submit(execute,job,lane);active[future]=(lane,job)
                save(OUT/'queue-status.json',dict(pid=os.getpid(),started=begin,updated=time.time(),active=[dict(lane=l,method=j[0],seed=j[1]) for l,j in active.values()],pending=pending,finished=finished))
                if not active:break
                completed,_=concurrent.futures.wait(active,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in completed:
                    lane,job=active.pop(future);row=future.result();finished.append(row);free.append(lane)
                    summarize()
                    if row['status'] not in ('completed','reused'):
                        # Stop launching new runs after a code/runtime failure; let active jobs finish.
                        pending=[]
            summarize()
        save(OUT/'queue-status.json',dict(pid=os.getpid(),started=begin,updated=time.time(),active=[],pending=[],finished=finished,status='complete' if len(finished)==len(JOBS) and all(r['status'] in ('completed','reused') for r in finished) else 'stopped_on_failure'))
        subprocess.run([HUBPY,'-m','reproduction.textzoom.structure_aux.publish'],cwd=ROOT,check=False)
        save(OUT/'gpu-release.json',dict(time=time.time(),all_child_training_processes_exited=True,physical_gpu_uuids=GPUS))
        print('QUEUE FINISHED; GPU processes exited',flush=True)

if __name__=='__main__':main()
