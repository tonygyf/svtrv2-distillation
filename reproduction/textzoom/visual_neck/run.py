"""Two-GPU fixed screen; only a preregistered pass opens seed43/44."""
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reproduction/results/textzoom/visual-neck'
RUNS=ROOT/'reproduction/runs/textzoom-visual-neck-20261117'
CONTAINER='svtrv2-structure-20261116'
HUBPY='/home/gyf/experiment_hub/venv/bin/python'
GPUS=['GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309','GPU-5900f330-83ab-510f-8948-89a73d5ec1a9']
METHODS=('baseline','plain','safm')


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def available(lane):
    raw=subprocess.check_output(['nvidia-smi',f'--id={GPUS[lane]}','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    memory,utilization=map(int,raw.replace(' ','').strip().split(','))
    return memory<2048 and utilization<10


def execute(job,lane):
    method,seed=job;folder=RUNS/f'{method}-seed{seed}'
    if (folder/'completed.json').exists():return {'method':method,'seed':seed,'status':'reused'}
    for _ in range(480):
        if available(lane):break
        time.sleep(15)
    else:return {'method':method,'seed':seed,'status':'GPU busy; not started'}
    folder.mkdir(parents=True,exist_ok=True)
    command=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane}','-e','OMP_NUM_THREADS=2',CONTAINER,
        'python','-u','-m','reproduction.textzoom.visual_neck.train','--method',method,'--seed',str(seed),'--output',str(folder.relative_to(ROOT))]
    save(folder/'job.json',dict(command=command,physical_gpu_uuid=GPUS[lane],started=time.time()))
    log=ROOT/'logs'/f'visual-neck-{method}-seed{seed}.log';log.parent.mkdir(exist_ok=True)
    begin=time.time()
    with log.open('a') as stream,log.with_suffix('.swan.log').open('a') as monitor:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        sidecar=subprocess.Popen([HUBPY,'-u','-m','reproduction.textzoom.visual_neck.swan',str(folder)],cwd=ROOT,stdout=monitor,stderr=subprocess.STDOUT)
        code=process.wait()
        if code:save(folder/'failed.json',dict(returncode=code,log=str(log),time=time.time()))
        try:sidecar.wait(timeout=30)
        except subprocess.TimeoutExpired:sidecar.terminate()
    result=dict(method=method,seed=seed,status='completed' if code==0 else 'failed',elapsed_seconds=time.time()-begin,returncode=code)
    save(folder/'job-result.json',result);print(json.dumps(result),flush=True)
    return result


def summary():
    rows=[]
    for p in sorted(RUNS.glob('*/completed.json')):
        r=json.loads(p.read_text());rows.append(dict(method=r['method'],seed=r['seed'],word=100*r['last']['accuracy'],cer=100*r['last']['cer'],neck_parameters=r['neck_parameters']))
    save(OUT/'comparison.json',dict(rows=rows,selection='fixed Last, exposed Dev837; exploratory'))
    if rows:
        with (OUT/'comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows


def batch(jobs):
    pending=list(jobs);active={};finished=[];begin=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        free=[0,1]
        while pending or active:
            while pending and free:
                lane=free.pop(0);job=pending.pop(0);active[pool.submit(execute,job,lane)]=(lane,job)
            save(OUT/'queue-status.json',dict(pid=os.getpid(),updated=time.time(),active=[dict(lane=x[0],method=x[1][0],seed=x[1][1]) for x in active.values()],pending=pending,finished=finished))
            done,_=concurrent.futures.wait(active,timeout=15,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                lane,job=active.pop(future);r=future.result();finished.append(r);free.append(lane);summary()
                if r['status'] not in ('completed','reused'):pending=[]
    return finished


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=json.loads((OUT/'protocol.json').read_text())
        for path,value in protocol['source_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==value,path
        screen=batch([(m,42) for m in METHODS])
        if len(screen)!=3 or any(r['status'] not in ('completed','reused') for r in screen):
            save(OUT/'queue-status.json',dict(status='stopped_on_failure',active=[],finished=screen));return
        rows=summary();s=next(r for r in rows if r['method']=='Neck-safm' and r['seed']==42)
        controls=[r for r in rows if r['method'] in ('Neck-baseline','Neck-plain') and r['seed']==42]
        passed=len(controls)==2 and all(r['cer']-s['cer']>=.3-1e-10 and s['word']>=r['word']-1e-10 for r in controls)
        save(OUT/'screen-decision.json',dict(passed=passed,criterion='SAFM vs BOTH controls: CER improvement >=0.3pp AND word accuracy not lower; fixed Last',rows=[r for r in rows if r['seed']==42]))
        extra=batch([(m,s) for s in (43,44) for m in METHODS]) if passed else []
        final=summary();ok=all(r['status'] in ('completed','reused') for r in screen+extra) and (not passed or len(extra)==6)
        save(OUT/'queue-status.json',dict(status='complete' if ok else 'stopped_on_failure',active=[],screen_passed=passed,finished=screen+extra))
        lines=['# Step3 视觉Neck执行结果','','固定Last，Dev837探索性。SAFM复用已有机制，单种子不代表原创性或显著性。','', '|方法|seed|词准确率 %|CER %|新增参数|','|---|---:|---:|---:|---:|']
        lines += [f"|{r['method']}|{r['seed']}|{r['word']:.3f}|{r['cer']:.3f}|{r['neck_parameters']}|" for r in final]
        lines += ['',f'单种子补种子门槛：{"通过，已按协议补种子" if passed else "未通过，停止本候选，不追加变体"}。', '没有运行Test/ESTR，也未改变backbone、输入尺寸或官方监督损失。']
        (OUT/'中文结果.md').write_text('\n'.join(lines)+'\n')
        subprocess.run([HUBPY,'-m','reproduction.textzoom.visual_neck.swan','--summary'],cwd=ROOT,check=False)
        save(OUT/'gpu-release.json',dict(time=time.time(),training_children_exited=True,physical_gpu_uuids=GPUS))

if __name__=='__main__':main()
