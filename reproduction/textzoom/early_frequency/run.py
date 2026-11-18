"""Three fixed seeds; one per idle GPU; all historical artifacts remain read-only."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time
from reproduction.textzoom.fused_necks.run import GPUS, PY, ROOT, save

OUT = ROOT/'reproduction/results/textzoom/early-frequency'
NEW = ROOT/'reproduction/runs/textzoom-early-frequency-20261118'
OLD = ROOT/'reproduction/runs/textzoom-fused-necks-20261117'
MODULE = 'reproduction.textzoom.early_frequency'
JOBS = [('freq', seed) for seed in (42, 43, 44)]


def command(lane, mode, seed, folder, smoke=False):
    container = 'svtrv2-structure-20261116' if lane < 2 else 'svtrv2-structure-gpu3-20261117'
    cmd = ['docker', 'exec', '--user', '1001:1001', '-e', f'CUDA_VISIBLE_DEVICES={lane if lane < 2 else 0}',
           '-e', 'OMP_NUM_THREADS=2', container, 'python', '-u', '-m', MODULE+'.train',
           '--method', mode, '--seed', str(seed), '--output', str(folder.relative_to(ROOT))]
    return cmd + (['--smoke-steps', '3'] if smoke else [])


def idle(lane):
    row = subprocess.check_output(['nvidia-smi', f'--id={GPUS[lane]}',
        '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    memory, utilization = map(int, row.strip().replace(' ', '').split(','))
    return memory < 2048 and utilization < 10


def execute(job, lane, smoke=False):
    mode, seed = job
    folder = (ROOT/'reproduction/diagnostics/early-frequency-20261118'/mode) if smoke else NEW/f'{mode}-seed{seed}'
    if (folder/'completed.json').exists():
        row = json.loads((folder/'completed.json').read_text())
        assert row['global_step'] == (3 if smoke else 3900) and row['smoke'] == smoke
        return dict(mode=mode, seed=seed, status='reused')
    for _ in range(480):
        if idle(lane):
            break
        time.sleep(15)
    else:
        raise RuntimeError(f'GPU{lane+1} busy: did not start {job}')
    folder.mkdir(parents=True, exist_ok=True)
    cmd = command(lane, mode, seed, folder, smoke)
    log = ROOT/'logs'/f'early-frequency-{mode}-s{seed}{"-smoke" if smoke else ""}.log'
    save(folder/'job.json', dict(command=cmd, physical_gpu_uuid=GPUS[lane], started=time.time(),
         log=str(log), protocol=str(OUT/'protocol.json')))
    with log.open('a') as stream, log.with_suffix('.swan.log').open('a') as swan:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        monitor = None if smoke else subprocess.Popen([PY, '-m', MODULE+'.swan', str(folder)],
                    cwd=ROOT, stdout=swan, stderr=subprocess.STDOUT)
        code = process.wait()
        if code:
            save(folder/'failed.json', dict(returncode=code, log=str(log)))
        if monitor:
            try:
                monitor.wait(timeout=30)
            except subprocess.TimeoutExpired:
                monitor.terminate()
                monitor.wait(timeout=10)
        if code:
            raise RuntimeError(f'{job} exited {code}; see {log}')
    row = json.loads((folder/'completed.json').read_text())
    assert row['global_step'] == (3 if smoke else 3900) and row['student_updated']
    return dict(mode=mode, seed=seed, status='completed', finished=time.time())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = 'import json; from '+MODULE+'.train import source_hashes; print(json.dumps(source_hashes()))'
        hashes = json.loads(subprocess.check_output(['docker', 'exec', 'svtrv2-structure-20261116',
                            'python', '-c', code], text=True))
        if (OUT/'protocol.json').exists():
            assert json.loads((OUT/'protocol.json').read_text())['source_sha256'] == hashes
        else:
            save(OUT/'protocol.json', dict(source_sha256=hashes, created=time.time(), jobs=JOBS,
                 epochs=30, optimizer_steps=3900, evaluation='fixed Last, exposed Dev837 only',
                 comparisons=['combined vs early SAFM (primary)', 'combined vs previous frequency fusion', 'combined vs retained SAFM+LSK+Reverse'],
                 used_gpus=[1, 2, 3], reserved_gpu=0, model_selection='no Test/ESTR; all three fixed jobs'))
            with tarfile.open(OUT/'source-bundle.tar.gz', 'w:gz') as archive:
                for path in hashes:
                    archive.add(ROOT/path, arcname=path)
        save(OUT/'queue-status.json', dict(status='preflight', pid=os.getpid(), active=[], pending=JOBS))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            checks = [pool.submit(execute, (mode, 42), lane, True)
                      for lane, mode in enumerate(('freq',))]
            for future in checks:
                future.result()
            save(OUT/'preflight-complete.json', dict(steps_each=3, methods=['freq'],
                 finite_gradients=True, student_updated=True))
            pending = list(JOBS)
            active, finished, free = {}, [], [0, 1, 2]
            while pending or active:
                while pending and free:
                    lane, job = free.pop(0), pending.pop(0)
                    active[pool.submit(execute, job, lane)] = (lane, job)
                save(OUT/'queue-status.json', dict(status='training', pid=os.getpid(), updated=time.time(),
                     active=[dict(gpu=v[0]+1, job=v[1]) for v in active.values()], pending=pending, finished=finished))
                done, _ = concurrent.futures.wait(active, timeout=15, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    lane, job = active.pop(future)
                    try:
                        finished.append(future.result())
                    except Exception as error:
                        finished.append(dict(mode=job[0], seed=job[1], status='failed', error=repr(error)))
                        pending.clear()
                    free.append(lane)
        complete = len(finished) == len(JOBS) and all(r['status'] in ('completed', 'reused') for r in finished)
        save(OUT/'queue-status.json', dict(status='complete' if complete else 'stopped', active=[],
             finished=finished, updated=time.time()))
        if complete:
            result = subprocess.run([PY, '-m', MODULE+'.report'], cwd=ROOT)
            save(OUT/'report-status.json', dict(returncode=result.returncode))
        save(OUT/'gpu-release.json', dict(time=time.time(), training_processes_exited=True,
             reserved_gpu=0, used_gpus=[1, 2, 3]))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save(OUT/'queue-status.json', dict(status='failed', error=repr(error)))
        raise
