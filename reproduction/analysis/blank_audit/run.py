"""Two idle-GPU inference workers, exclusive suite lock, no training entry."""
import fcntl
import os
import subprocess
import sys
import time
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import save, read
from reproduction.textzoom.order_controls.run import GPUS, gpu_state
from reproduction.analysis.blank_audit.registry import OUT, prepare, guard


def main():
    prepare(); guard()
    with (ROOT / 'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        states = [gpu_state(g) for g in GPUS]
        assert all(not s['processes'] and s['memory_mib'] < 1024 and s['utilization_percent'] < 5 for s in states), 'Authorized GPUs are occupied; no jobs launched'
        save(OUT / 'gpu-check.json', states)
        active = []
        try:
            save(OUT / 'progress.json', dict(status='inference', started_at=time.time(), no_training=True))
            for task, gpu in zip(['a', 'b'], GPUS):
                env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='2')
                log = (ROOT / f'logs/blank-audit-{task}.log').open('a')
                process = subprocess.Popen([sys.executable, '-u', '-m', 'reproduction.analysis.blank_audit.infer', '--task', task],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                active.append((task, process, log))
            # Workers are bounded; wait for both even if one fails, then report all exit codes.
            exits = {}
            for task, process, log in active:
                exits[task] = process.wait(); log.close()
            assert all(code == 0 for code in exits.values()), exits
            guard(); save(OUT / 'progress.json', dict(status='analyzing', no_training=True, updated=time.time()))
            subprocess.run([sys.executable, '-m', 'reproduction.analysis.blank_audit.analyze'], cwd=ROOT, check=True)
            guard(); save(OUT / 'gpu-release.json', dict(states=[gpu_state(g) for g in GPUS],
                worker_exit_codes=exits, finished=True, completed_at=time.time()))
            save(OUT / 'progress.json', dict(status='complete', no_training=True, completed_at=time.time()))
        except Exception as error:
            save(OUT / 'progress.json', dict(status='failed', error=str(error), no_training=True, updated=time.time())); raise


if __name__ == '__main__': main()
