"""Independent GPU lanes for the four predeclared long runs."""
import argparse
import fcntl
import os
import subprocess
import time

from reproduction.textzoom.two_routes.run import JOBS, PY, ROOT, run_command, save


OUT = ROOT / 'reproduction/runs/textzoom-long-dev-20261122'
LANES = {0: ('original', 'reverse'), 3: ('tiny', 'fused')}


def wait_for_gpu(gpu):
    while True:
        data = subprocess.check_output(
            ['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used,utilization.gpu',
             '--format=csv,noheader,nounits'], text=True)
        memory, utilization = (int(value) for value in data.strip().split(','))
        if memory < 2048 and utilization < 10:
            return
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, choices=LANES, required=True)
    args = parser.parse_args()
    gpu = args.gpu
    arms = LANES[gpu]
    job = next(item for item in JOBS if item['gpu'] == gpu)
    OUT.mkdir(parents=True, exist_ok=True)
    status = OUT / f'gpu{gpu}.json'
    with (OUT / f'gpu{gpu}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finished = []
        for index, arm in enumerate(arms):
            folder = OUT / f'{arm}-seed42'
            folder.mkdir(exist_ok=True)
            if (folder / 'completed.json').exists():
                finished.append({'arm': arm, 'status': 'complete'})
                continue
            (folder / 'failed.json').unlink(missing_ok=True)
            queue = dict(gpu=gpu, pid=os.getpid(), active=arm, queued=arms[index + 1:], finished=finished)
            save(status, dict(**queue, status='waiting_for_gpu'))
            wait_for_gpu(gpu)
            save(status, dict(**queue, status='training', started=time.time()))
            with (folder / 'swan.log').open('a') as stream:
                monitor = subprocess.Popen([PY, '-u', '-m', 'reproduction.textzoom.long_dev.swan', str(folder)],
                                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            try:
                run_command(job, ['reproduction.textzoom.long_dev.train', '--arm', arm,
                                  '--output', str(folder.relative_to(ROOT))], folder / 'train.log')
                assert (folder / 'completed.json').exists()
                finished.append({'arm': arm, 'status': 'complete'})
            except Exception as error:
                save(folder / 'failed.json', dict(error=repr(error)))
                finished.append({'arm': arm, 'status': 'failed'})
            finally:
                try:
                    monitor.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    monitor.terminate()
                    monitor.wait()
        save(status, dict(gpu=gpu, status='finished', active=None, queued=[], finished=finished))


if __name__ == '__main__':
    main()
