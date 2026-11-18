"""Extend the frozen early-Neck experiment without editing its active sources."""
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from reproduction.textzoom.fused_necks.run import ROOT, PY, GPUS, save

OUT=ROOT/'reproduction/results/textzoom/early-neck-repeat'
RUNS=ROOT/'reproduction/runs/textzoom-early-neck-20261117'
BASE=ROOT/'reproduction/runs/textzoom-fused-necks-20261117'
MODULE='reproduction.textzoom.early_neck'
LANES=[[('safm',43),('plain',44)],[('plain',43)],[('safm',44)]]


def execute(mode,seed,lane):
    folder=RUNS/f'{mode}-seed{seed}'
    if (folder/'completed.json').exists():
        row=json.loads((folder/'completed.json').read_text())
        assert row['global_step']==3900 and not row['smoke']
        return dict(mode=mode,seed=seed,status='reused')
    for _ in range(480):
        raw=subprocess.check_output(['nvidia-smi',f'--id={GPUS[lane]}','--query-gpu=memory.used,utilization.gpu',
             '--format=csv,noheader,nounits'],text=True)
        memory,util=map(int,raw.replace(' ','').strip().split(','))
        if memory<2048 and util<10:break
        time.sleep(15)
    else:raise RuntimeError(f'GPU{lane+1} busy; no job started')
    container='svtrv2-structure-20261116' if lane<2 else 'svtrv2-structure-gpu3-20261117'
    cmd=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane if lane<2 else 0}',
         '-e','OMP_NUM_THREADS=2',container,'python','-u','-m',MODULE+'.train','--method',mode,
         '--seed',str(seed),'--output',str(folder.relative_to(ROOT))]
    log=ROOT/'logs'/f'early-neck-{mode}-s{seed}.log'
    save(folder/'job.json',dict(command=cmd,physical_gpu=lane+1,started=time.time(),log=str(log),
         extension_protocol=str(OUT/'protocol.json')))
    with log.open('a') as stream,log.with_suffix('.swan.log').open('a') as swan:
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        monitor=subprocess.Popen([PY,'-m',MODULE+'.swan',str(folder)],cwd=ROOT,stdout=swan,stderr=subprocess.STDOUT)
        code=process.wait()
        if code:save(folder/'failed.json',dict(returncode=code,log=str(log)))
        try:monitor.wait(timeout=30)
        except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
        assert code==0,f'{mode}/{seed} failed; see {log}'
    row=json.loads((folder/'completed.json').read_text())
    assert row['global_step']==3900 and row['student_updated'] and not row['smoke']
    return dict(mode=mode,seed=seed,status='completed',finished=time.time())


def report():
    from reproduction.textzoom.fused_necks.report import norm,load
    from rapidfuzz.distance import Levenshtein
    rows=[];inputs={}
    for method in ('baseline','safm','plain'):
        for seed in (42,43,44):
            folder=(BASE/f'safm_lsk-seed{seed}') if method=='baseline' else RUNS/f'{method}-seed{seed}'
            completed=json.loads((folder/'completed.json').read_text())
            assert completed['global_step']==3900 and not completed['smoke']
            cfg=json.loads((folder/'config.json').read_text())
            records=load(folder/'last-dev-predictions.jsonl')
            assert len({r['sample_id'] for r in records})==len(records)==837
            errors={'S':0,'D':0,'I':0};words=characters=predicted=0
            for r in records:
                gt,pred=norm(r['ground_truth']),norm(r['prediction'])
                assert r['edits']==Levenshtein.distance(gt,pred) and bool(r['correct'])==(gt==pred)
                words+=gt==pred;characters+=len(gt);predicted+=len(pred)
                for op in Levenshtein.editops(gt,pred):errors[{'replace':'S','delete':'D','insert':'I'}[op.tag]]+=1
            assert abs(completed['last']['accuracy']-words/837)<1e-12
            assert abs(completed['last']['cer']-sum(errors.values())/characters)<1e-12
            events=[r for r in load(folder/'events.jsonl') if r['event']=='transfer_epoch']
            assert len(events)==30
            key_fields=('sample_order_sha256','augmented_input_sha256','auxiliary_input_sha256','infeasible_ids')
            if method=='baseline':inputs[seed]=(cfg,events)
            else:
                original,reference=inputs[seed]
                assert cfg['initialization_base_sha256']==original['initialization_base_sha256']
                assert all(all(a[k]==b[k] for k in key_fields) for a,b in zip(events,reference))
            rows.append(dict(method=method,seed=seed,word=100*words/837,cer=100*sum(errors.values())/characters,
                 **errors,predicted_characters=predicted,neck_parameters=completed['neck_parameters']))
    summaries=[]
    for method in ('baseline','safm','plain'):
        group=[r for r in rows if r['method']==method]
        summaries.append(dict(method=method,n=3,word=statistics.mean(r['word'] for r in group),
             word_sd=statistics.stdev(r['word'] for r in group),cer=statistics.mean(r['cer'] for r in group),
             cer_sd=statistics.stdev(r['cer'] for r in group)))
    pairs=[]
    for candidate,control in [('safm','baseline'),('plain','baseline'),('safm','plain')]:
        for seed in (42,43,44):
            a=next(r for r in rows if r['method']==candidate and r['seed']==seed)
            b=next(r for r in rows if r['method']==control and r['seed']==seed)
            pairs.append(dict(candidate=candidate,control=control,seed=seed,word_pp=a['word']-b['word'],cer_pp=a['cer']-b['cer']))
    save(OUT/'comparison.json',dict(rows=rows,summaries=summaries,paired_differences=pairs,
         fixed_last=True,shared_data_and_initialization_verified=True,scope='Dev837 exploratory; no Test/ESTR'))
    with (OUT/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    labels={'baseline':'保留SAFM＋LSK＋Reverse','safm':'额外早层SAFM','plain':'额外早层普通卷积'}
    lines=['# 早层介入三种子结果','','同一固定训练协议；只增加stage0早层模块；保留原末端SAFM＋LSK和Reverse。固定Last，已暴露Dev837探索；无Test/ESTR。','',
           '|方法|词准均值±样本SD %|CER均值±样本SD %|','|---|---:|---:|']
    lines += [f"|{labels[r['method']]}|{r['word']:.3f}±{r['word_sd']:.3f}|{r['cer']:.3f}±{r['cer_sd']:.3f}|" for r in summaries]
    lines+=['','逐种子差值、S/D/I和参数见comparison.json；初始化、输入及CTC异常记录已与同种子旧基线逐轮匹配。仅三种子不构成独立泛化证明。']
    (OUT/'中文结果.md').write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(OUT/'protocol.json',dict(created=time.time(),extra_jobs=LANES,epochs=30,steps=3900,
             seeds=[42,43,44],reuse='GPU0 retains original two seed42 jobs; add only four jobs on GPU1/2/3',
             original_protocol_sha256=hashlib.sha256((ROOT/'reproduction/results/textzoom/early-neck/protocol.json').read_bytes()).hexdigest(),
             extension_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),selection='fixed Last; Dev837 only; all results reported'))
        save(OUT/'queue-status.json',dict(status='training',pid=os.getpid(),lanes=LANES,used_gpus=[1,2,3]))
        def lane_jobs(lane):return [execute(mode,seed,lane) for mode,seed in LANES[lane]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(lane_jobs,lane) for lane in range(3)]
            results=[future.result() for future in futures]
        save(OUT/'gpu-release.json',dict(time=time.time(),used_gpus=[1,2,3],extension_training_processes_exited=True))
        save(OUT/'queue-status.json',dict(status='waiting_for_seed42',pid=os.getpid(),finished=results))
        for _ in range(720):
            if all((RUNS/f'{mode}-seed42/completed.json').exists() for mode in ('safm','plain')):break
            if (ROOT/'reproduction/results/textzoom/early-neck/queue-status.json').exists():
                old=json.loads((ROOT/'reproduction/results/textzoom/early-neck/queue-status.json').read_text())
                assert old['status']!='failed',old
            time.sleep(10)
        else:raise TimeoutError('Seed42 not finished within two hours; no further training added')
        report()
        save(OUT/'queue-status.json',dict(status='complete',finished=results,updated=time.time()))


if __name__=='__main__':
    try:main()
    except Exception as error:
        save(OUT/'queue-status.json',dict(status='failed',error=repr(error)))
        raise
