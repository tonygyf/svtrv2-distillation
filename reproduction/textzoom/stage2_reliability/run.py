"""Three isolated GPU lanes; retain GPU0 and every historical artifact."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reproduction/results/textzoom/stage2-reliability'
OLD=ROOT/'reproduction/runs/textzoom-visual-neck-20261117'
NEW=ROOT/'reproduction/runs/textzoom-stage2-reliability-20261117'
PY='/home/gyf/experiment_hub/venv/bin/python'
GPUS=['GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309','GPU-5900f330-83ab-510f-8948-89a73d5ec1a9','GPU-6f82ff51-8483-7893-bff5-45877eecf6c8']
JOBS=[('new',method,seed) for seed in (42,43,44) for method in ('fixed','adaptive')]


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
    module='reproduction.textzoom.stage2_reliability'
    command=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane if lane<2 else 0}','-e','OMP_NUM_THREADS=2',container,
        'python','-u','-m',module+'.train','--method',method,'--seed',str(seed),'--output',str(folder.relative_to(ROOT))]
    log=ROOT/'logs'/f'stage2-reliability-{kind}-{method}-s{seed}.log'
    save(folder/'extension-job.json',dict(command=command,physical_gpu_uuid=GPUS[lane],started=time.time(),override='Stage2 reliability weights only; fixed/adaptive seeds42/43/44; ties and small gains retained'))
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


def preflight():
    for method in ('fixed','adaptive'):
        folder=ROOT/'reproduction/diagnostics/stage2-reliability-20261117'/method
        if (folder/'completed.json').exists():
            row=json.loads((folder/'completed.json').read_text())
            assert row['smoke'] and row['global_step']==3
            continue
        raw=subprocess.check_output(['nvidia-smi',f'--id={GPUS[0]}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        mem,util=map(int,raw.replace(' ','').strip().split(','))
        assert mem<2048 and util<10, 'GPU busy; preflight must not interfere'
        command=['docker','exec','--user','1001:1001','-e','CUDA_VISIBLE_DEVICES=0','-e','OMP_NUM_THREADS=2','svtrv2-structure-20261116',
            'python','-u','-m','reproduction.textzoom.stage2_reliability.train','--method',method,'--seed','42','--output',str(folder.relative_to(ROOT)),'--smoke-steps','3']
        with (ROOT/'logs'/f'stage2-reliability-smoke-{method}.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        row=json.loads((folder/'completed.json').read_text())
        assert row['smoke'] and row['global_step']==3 and row['student_updated']
        config=json.loads((folder/'config.json').read_text())
        assert config['source_sha256']==json.loads((OUT/'protocol.json').read_text())['source_sha256']
        events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
        assert any(r['event']=='train' and r['grad_norm']>0 for r in events)
    save(OUT/'preflight-complete.json',dict(smokes=['fixed','adaptive'],steps_each=3,student_updated=True,finite_gradients=True))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(OUT/'queue-status.json',dict(status='preflight',pid=os.getpid(),active=[],pending=JOBS))
        preflight()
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
        if len(finished)==len(JOBS) and all(r['status'] in ('completed','reused') for r in finished):
            result=subprocess.run([PY,'-m','reproduction.textzoom.stage2_reliability.report'],cwd=ROOT,check=False)
            save(OUT/'report-status.json',dict(returncode=result.returncode))
        save(OUT/'gpu-release.json',dict(time=time.time(),training_processes_exited=True,reserved_gpu=0,used_gpus=[1,2,3]))

if __name__=='__main__':
    try:main()
    except Exception as error:
        save(OUT/'queue-status.json',dict(status='failed',error=repr(error)))
        raise
