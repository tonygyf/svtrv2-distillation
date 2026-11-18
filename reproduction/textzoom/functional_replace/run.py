"""One candidate and its cold-start control, seed42; no automatic next module."""
import concurrent.futures
import csv
import fcntl
import json
import os
import subprocess
import tarfile
import time
from reproduction.textzoom.fused_necks.run import ROOT,PY,GPUS,save

OUT=ROOT/'reproduction/results/textzoom/functional-replace'
RUNS=ROOT/'reproduction/runs/textzoom-functional-replace-20261118'
MODULE='reproduction.textzoom.functional_replace'


def execute(mode,lane,smoke=False):
    folder=(ROOT/'reproduction/diagnostics/functional-replace-20261118'/mode) if smoke else RUNS/f'{mode}-seed42'
    if (folder/'completed.json').exists():
        row=json.loads((folder/'completed.json').read_text())
        assert row['global_step']==(3 if smoke else 3900) and row['smoke']==smoke
        return dict(mode=mode,status='reused')
    for _ in range(480):
        memory,util=map(int,subprocess.check_output(['nvidia-smi',f'--id={GPUS[lane]}','--query-gpu=memory.used,utilization.gpu',
             '--format=csv,noheader,nounits'],text=True).replace(' ','').strip().split(','))
        if memory<2048 and util<10:break
        time.sleep(15)
    else:raise RuntimeError(f'GPU{lane+1} busy; no job started')
    cmd=['docker','exec','--user','1001:1001','-e',f'CUDA_VISIBLE_DEVICES={lane}','-e','OMP_NUM_THREADS=2',
         'svtrv2-structure-20261116','python','-u','-m',MODULE+'.train','--method',mode,'--seed','42',
         '--output',str(folder.relative_to(ROOT))]
    if smoke:cmd+=['--smoke-steps','3']
    log=ROOT/'logs'/f'functional-replace-{mode}-s42{"-smoke" if smoke else ""}.log'
    save(folder/'job.json',dict(command=cmd,physical_gpu=lane+1,started=time.time(),log=str(log)))
    with log.open('a') as stream,log.with_suffix('.swan.log').open('a') as swan:
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        monitor=None if smoke else subprocess.Popen([PY,'-m',MODULE+'.swan',str(folder)],cwd=ROOT,stdout=swan,stderr=subprocess.STDOUT)
        code=process.wait()
        if code:save(folder/'failed.json',dict(returncode=code,log=str(log)))
        if monitor:
            try:monitor.wait(timeout=30)
            except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
        assert code==0,f'{mode} failed; see {log}'
    row=json.loads((folder/'completed.json').read_text())
    assert row['global_step']==(3 if smoke else 3900) and row['student_updated']
    return dict(mode=mode,status='completed')


def report():
    rows=[]
    for mode in ('pretrained','reset','convglu'):
        folder=(ROOT/'reproduction/runs/textzoom-visual-neck-20261117/baseline-seed42') if mode=='pretrained' else RUNS/f'{mode}-seed42'
        r=json.loads((folder/'completed.json').read_text());assert r['global_step']==3900 and not r['smoke']
        cfg=json.loads((folder/'config.json').read_text())
        original=ROOT/'reproduction/runs/textzoom-visual-neck-20261117/baseline-seed42'
        old=json.loads((original/'config.json').read_text())
        assert cfg['initialization_base_sha256']==old['initialization_base_sha256']
        epochs=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines() if json.loads(x)['event']=='transfer_epoch']
        reference=[json.loads(x) for x in (original/'events.jsonl').read_text().splitlines() if json.loads(x)['event']=='transfer_epoch']
        assert len(epochs)==len(reference)==30
        assert all(all(a[k]==b[k] for k in ('sample_order_sha256','augmented_input_sha256','infeasible_ids')) for a,b in zip(epochs,reference))
        rows.append(dict(mode=mode,seed=42,word=100*r['last']['accuracy'],cer=100*r['last']['cer'],
             replacement_parameters=33088 if mode=='pretrained' else cfg['replacement_parameters']))
    baseline=rows[0];candidate=rows[2]
    passed=candidate['word']>=baseline['word']-1e-10 and candidate['cer']<=baseline['cer']+1e-10
    decision=dict(exploratory_pass=passed,criterion='fixed Last: word >= original pretrained baseline AND CER <= baseline; exact ties accepted',
         scope='single-seed screening only; no significance or generalization claim',
         word_vs_reset_pp=candidate['word']-rows[1]['word'],cer_vs_reset_pp=candidate['cer']-rows[1]['cer'])
    save(OUT/'comparison.json',dict(rows=rows,decision=decision,shared_training_protocol_verified=True))
    with (OUT/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    labels={'pretrained':'原FFN保留预训练','reset':'原FFN重新初始化','convglu':'仅首个FFN换ConvGLU'}
    lines=['# 功能替换第一项：ConvGLU','','单LR官方对齐；seed42；固定Last；不启用Neck、课程或KD；Dev837探索。','',
           '|方案|词准 %|CER %|目标FFN参数|','|---|---:|---:|---:|']
    lines += [f"|{labels[r['mode']]}|{r['word']:.3f}|{r['cer']:.3f}|{r['replacement_parameters']}|" for r in rows]
    lines+=['','探索门槛：'+('通过，可保留候选；尚非稳定提升。' if passed else '未通过；不自动堆叠其他模块。'),
            '打平允许保留；两指标权衡须单列。只超过重置对照不等于超过原模型。初始化和逐轮输入/CTC记录已核对。']
    (OUT/'中文结果.md').write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        code='import json; from '+MODULE+'.train import source_hashes; print(json.dumps(source_hashes()))'
        hashes=json.loads(subprocess.check_output(['docker','exec','svtrv2-structure-20261116','python','-c',code],text=True))
        if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())['source_sha256']==hashes
        else:
            save(OUT/'protocol.json',dict(created=time.time(),source_sha256=hashes,branch='research/functional-replacement',
                 jobs=[['reset',42],['convglu',42]],epochs=30,steps=3900,baseline_reused=True,
                 criterion='Word>=original baseline and CER<=original baseline; ties accepted; fixed Last; Dev837 only'))
            with tarfile.open(OUT/'source-bundle.tar.gz','w:gz') as archive:
                for path in hashes:archive.add(ROOT/path,arcname=path)
        save(OUT/'queue-status.json',dict(status='preflight',pid=os.getpid()))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            checks=[pool.submit(execute,mode,lane,True) for lane,mode in enumerate(('reset','convglu'))]
            for f in checks:f.result()
            save(OUT/'preflight-complete.json',dict(steps_each=3,methods=['reset','convglu'],gradients_finite=True))
            save(OUT/'queue-status.json',dict(status='training',pid=os.getpid(),used_gpus=[1,2],jobs=[['reset',42],['convglu',42]]))
            jobs=[pool.submit(execute,mode,lane) for lane,mode in enumerate(('reset','convglu'))]
            results=[f.result() for f in jobs]
        report()
        save(OUT/'queue-status.json',dict(status='complete',finished=results,updated=time.time()))
        save(OUT/'gpu-release.json',dict(training_processes_exited=True,used_gpus=[1,2],time=time.time()))


if __name__=='__main__':
    try:main()
    except Exception as error:
        save(OUT/'queue-status.json',dict(status='failed',error=repr(error)))
        raise
