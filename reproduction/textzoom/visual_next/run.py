"""One fixed research line per physical GPU, three seeds each."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reproduction/results/textzoom/visual-next'
OLD=ROOT/'reproduction/runs/textzoom-visual-neck-20261117'
NEW=ROOT/'reproduction/runs/textzoom-visual-next-20261117'
PY='/home/gyf/experiment_hub/venv/bin/python'
GPUS=['GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309','GPU-5900f330-83ab-510f-8948-89a73d5ec1a9','GPU-6f82ff51-8483-7893-bff5-45877eecf6c8']
METHODS=('safm_reverse','lsk','lsk_global')


def save(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def execute(lane,seed,smoke=False):
    method=METHODS[lane]
    folder=(ROOT/'reproduction/diagnostics/visual-next-20261117'/method) if smoke else NEW/f'{method}-seed{seed}'
    if (folder/'completed.json').exists():return dict(method=method,seed=seed,status='reused')
    for _ in range(240):
        raw=subprocess.check_output(['nvidia-smi',f'--id={GPUS[lane]}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        mem,util=map(int,raw.replace(' ','').strip().split(','))
        if mem<2048 and util<10:break
        time.sleep(15)
    else:raise RuntimeError(f'GPU {lane+1} busy; job not started')
    module='reproduction.textzoom.visual_next'
    container='svtrv2-structure-20261116' if lane<2 else 'svtrv2-structure-gpu3-20261117'
    entry='.reverse_train' if method=='safm_reverse' else '.train'
    command=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane if lane<2 else 0}','-e','OMP_NUM_THREADS=2',container,
             'python','-u','-m',module+entry,'--method',method,'--seed',str(seed),'--output',str(folder.relative_to(ROOT))]
    if smoke:command+=['--smoke-steps','3']
    log=ROOT/'logs'/f'visual-next-{method}-s{seed}{"-smoke" if smoke else ""}.log'
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/'job.json',dict(command=command,gpu=lane+1,started=time.time()))
    monitor=None
    with log.open('a') as stream,log.with_suffix('.swan.log').open('a') as swan:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if not smoke:monitor=subprocess.Popen([PY,'-m',module+'.swan',str(folder)],cwd=ROOT,stdout=swan,stderr=subprocess.STDOUT)
        code=process.wait()
        if code:save(folder/'failed.json',dict(returncode=code,log=str(log)))
        if monitor:
            try:monitor.wait(timeout=30)
            except subprocess.TimeoutExpired:monitor.terminate()
    if code:raise RuntimeError(f'{method} seed{seed} failed; see {log}')
    result=json.loads((folder/'completed.json').read_text());cfg=json.loads((folder/'config.json').read_text())
    assert result['global_step']==(3 if smoke else 3900) and result['student_updated']
    assert cfg['source_sha256']==json.loads((OUT/'protocol.json').read_text())['source_sha256']
    save(OUT/f'lane{lane+1}.json',dict(method=method,seed=seed,smoke=smoke,status='completed',finished=time.time()))
    return dict(method=method,seed=seed,status='completed')


def run_lane(lane):
    return [execute(lane,seed) for seed in (42,43,44)]


def main():
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(OUT/'queue-status.json',dict(status='preflight',pid=os.getpid(),lanes=METHODS))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            checks=[f.result() for f in [pool.submit(execute,lane,42,True) for lane in range(3)]]
            save(OUT/'preflight-complete.json',dict(checks=checks))
            save(OUT/'queue-status.json',dict(status='training',pid=os.getpid(),lanes=METHODS,seeds=[42,43,44]))
            results=[f.result() for f in [pool.submit(run_lane,lane) for lane in range(3)]]
        save(OUT/'queue-status.json',dict(status='complete',results=results))
        result=subprocess.run([PY,'-m','reproduction.textzoom.visual_next.report'],cwd=ROOT)
        save(OUT/'report-status.json',dict(returncode=result.returncode))
        save(OUT/'gpu-release.json',dict(training_processes_exited=True,used_gpus=[1,2,3],reserved_gpu=0))

if __name__=='__main__':
    try:main()
    except Exception as error:
        save(OUT/'queue-status.json',dict(status='failed',error=repr(error)));raise
