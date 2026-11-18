"""One additionally authorized GPU0; two fixed seed42 exploratory runs."""
import fcntl
import json
import os
import subprocess
import tarfile
import time
from reproduction.textzoom.fused_necks.run import ROOT, PY, save

OUT=ROOT/'reproduction/results/textzoom/early-neck'
NEW=ROOT/'reproduction/runs/textzoom-early-neck-20261117'
OLD=ROOT/'reproduction/runs/textzoom-fused-necks-20261117'
CONTAINER='svtrv2-early-gpu0-20261117'
MODULE='reproduction.textzoom.early_neck'


def execute(mode,smoke=False):
    folder=(ROOT/'reproduction/diagnostics/early-neck-20261117'/mode) if smoke else NEW/f'{mode}-seed42'
    if (folder/'completed.json').exists():
        result=json.loads((folder/'completed.json').read_text())
        assert result['global_step']==(3 if smoke else 3900) and result['smoke']==smoke
        return
    memory,util=map(int,subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True).replace(' ','').strip().split(','))
    assert memory<2048 and util<10,'GPU0 busy; no training started'
    cmd=['docker','exec','--user','1001:1001','-e','USER=gyf','-e','LOGNAME=gyf','-e','CUDA_VISIBLE_DEVICES=0','-e','OMP_NUM_THREADS=2',CONTAINER,
        'python','-u','-m',MODULE+'.train','--method',mode,'--seed','42','--output',str(folder.relative_to(ROOT))]
    if smoke:cmd+=['--smoke-steps','3']
    log=ROOT/'logs'/f'early-neck-{mode}-s42{"-smoke" if smoke else ""}.log'
    save(folder/'job.json',dict(command=cmd,physical_gpu=0,started=time.time(),log=str(log)))
    with log.open('a') as stream,log.with_suffix('.swan.log').open('a') as swan:
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        monitor=None if smoke else subprocess.Popen([PY,'-m',MODULE+'.swan',str(folder)],cwd=ROOT,stdout=swan,stderr=subprocess.STDOUT)
        code=process.wait()
        if code:save(folder/'failed.json',dict(returncode=code,log=str(log)))
        if monitor:
            try:monitor.wait(timeout=30)
            except subprocess.TimeoutExpired:monitor.terminate();monitor.wait(timeout=10)
        assert code==0,f'Training failed; see {log}'
    result=json.loads((folder/'completed.json').read_text())
    assert result['global_step']==(3 if smoke else 3900) and result['student_updated']


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        code='import json; from '+MODULE+'.train import source_hashes; print(json.dumps(source_hashes()))'
        hashes=json.loads(subprocess.check_output(['docker','exec','-e','USER=gyf','-e','LOGNAME=gyf',CONTAINER,'python','-c',code],text=True))
        if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())['source_sha256']==hashes
        else:
            save(OUT/'protocol.json',dict(source_sha256=hashes,created=time.time(),methods=['safm','plain'],seeds=[42],
                epochs=30,steps=3900,gpu=0,selection='fixed Last; exposed Dev837 exploratory only; no Test/ESTR',
                authorization='User explicitly offered one additional GPU for an alternative direction'))
            with tarfile.open(OUT/'source-bundle.tar.gz','w:gz') as archive:
                for path in hashes:archive.add(ROOT/path,arcname=path)
        save(OUT/'queue-status.json',dict(status='preflight',pid=os.getpid(),gpu=0))
        for mode in ('safm','plain'):execute(mode,True)
        save(OUT/'preflight-complete.json',dict(methods=['safm','plain'],steps_each=3,student_updated=True))
        finished=[]
        for mode in ('safm','plain'):
            save(OUT/'queue-status.json',dict(status='training',pid=os.getpid(),gpu=0,active=mode,finished=finished,updated=time.time()))
            execute(mode);finished.append(mode)
        save(OUT/'queue-status.json',dict(status='complete',gpu=0,active=None,finished=finished,updated=time.time()))
        result=subprocess.run([PY,'-m',MODULE+'.report'],cwd=ROOT)
        save(OUT/'report-status.json',dict(returncode=result.returncode))
        save(OUT/'gpu-release.json',dict(time=time.time(),gpu=0,training_processes_exited=True))


if __name__=='__main__':
    try:main()
    except Exception as error:
        save(OUT/'queue-status.json',dict(status='failed',error=repr(error)))
        raise
