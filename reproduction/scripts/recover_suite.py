"""Continue interrupted methods in a healthy CDI container on idle GPUs only.

Runs on the host. Existing training processes remain authoritative and are never
stopped or duplicated. Completed stages are reused by the existing run() launcher.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
METHODS = ['none', 'kd', 'rld', 'skd', 'rld_skd']


def command(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def occupied_uuids(output):
    occupied = set()
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 2 or not row[0].startswith('GPU-') or not row[1].strip().isdigit():
            raise ValueError(f'Unexpected compute-process query: {row}')
        occupied.add(row[0].strip())
    return occupied


def active_methods(containers):
    active = set()
    for container in containers:
        output = command(['docker', 'top', container, '-eo', 'pid,stat,args'])
        for line in output.splitlines()[1:]:
            fields = line.split(maxsplit=2)
            if len(fields) != 3 or fields[1].startswith('Z'):
                continue
            match = re.search(r'python\s+-m\s+reproduction\.train\b.*?--method\s+(\w+)', fields[2])
            if match:
                active.add(match[1])
            evaluation = re.search(r'python\s+-m\s+reproduction\.evaluate\b.*?/runs/full/(\w+)/stage2/', fields[2])
            if evaluation:
                active.add(evaluation[1])
    return active


def full_report_complete(method):
    path = ROOT / f'reproduction/results/full-{method}.json'
    if not path.exists():
        return False
    report = json.loads(path.read_text())
    rows = report['rows']
    pairs = {(r['dataset'], r['condition']) for r in rows}
    manifest = json.loads((ROOT / 'reproduction/results/data-manifest.json').read_text())
    datasets = {item['path'].rsplit('/', 1)[0] for item in manifest['files']
                if item['path'].split('/')[0] in {'evaluation', 'u14m', 'OST'}}
    expected = {(dataset, condition) for dataset in datasets for condition in ['clean', 'dark', 'noise', 'blur']}
    if (len(datasets) != 15 or len(rows) != 60 or pairs != expected or
            any(r['partial'] or r['samples'] != r['dataset_samples'] or r['samples'] <= 0 for r in rows)):
        raise ValueError(f'Incomplete full evaluation report: {path}')
    for stage in [1, 2]:
        payload = json.loads((ROOT / f'reproduction/runs/full/{method}/stage{stage}/completed.json').read_text())
        if (payload['method'] != method or payload['stage'] != stage or payload['seed'] != 42 or
                payload['smoke'] or payload['epochs'] != 20 or payload['data_ratio'] != 1):
            raise ValueError(f'Incorrect full-stage budget: {method}, {stage}')
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--container', default='svtrv2-cdi-recovery')
    parser.add_argument('--old-container', default='svtrv2-distillation')
    parser.add_argument('--host-gpu', type=int, choices=[1, 2, 3])
    parser.add_argument('--serial', action='store_true')
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        assert occupied_uuids('GPU-a, 123\nGPU-b, 456\n') == {'GPU-a', 'GPU-b'}
        assert occupied_uuids('') == set()
        try:
            occupied_uuids('GPU-a, N/A')
        except ValueError:
            pass
        else:
            raise AssertionError('An ambiguous GPU query was treated as idle')
        print('PASS: GPU occupancy parsing, empty query, ambiguous-query rejection')
        return
    os.chdir(ROOT)
    lock_path = ROOT / 'logs/full-pipeline.lock'
    if not lock_path.exists():
        lock_path.write_text('')
    lock = lock_path.open('r')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    probe = ('import json,torch; assert torch.cuda.is_available(); '
             'print(json.dumps({i:"GPU-"+str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") '
             'for i in range(torch.cuda.device_count())}))')
    mapping = {int(k): v for k, v in json.loads(command(['docker', 'exec', args.container, 'python', '-c', probe])).items()}
    host_gpus = list(csv.reader(command(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits']).splitlines(), skipinitialspace=True))
    allowed = {uuid.strip() for index, uuid in host_gpus if int(index) in {1, 2, 3}}
    if not mapping or len(set(mapping.values())) != len(mapping) or not set(mapping.values()) <= allowed:
        raise RuntimeError(f'Unexpected recovery GPU mapping: {mapping}')
    if args.host_gpu is not None:
        chosen = {uuid.strip() for index, uuid in host_gpus if int(index) == args.host_gpu}
        mapping = {logical: uuid for logical, uuid in mapping.items() if uuid in chosen}
        if len(mapping) != 1:
            raise RuntimeError(f'Requested host GPU {args.host_gpu} is not mapped in recovery container')
    print('RECOVERY GPU MAP', json.dumps(mapping), flush=True)
    running = {}
    while True:
        for method, (process, stream, logical) in list(running.items()):
            status = process.poll()
            if status is None:
                continue
            stream.close()
            del running[method]
            if status != 0 or not full_report_complete(method):
                raise RuntimeError(f'Recovery method {method} failed, exit={status}; inspect logs/recovery-{method}.log')
            print('COMPLETE', method, flush=True)
            subprocess.run([sys.executable, '-m', 'reproduction.scripts.report'], check=True, stdout=subprocess.DEVNULL)
        completed = {method for method in METHODS if full_report_complete(method)}
        if len(completed) == len(METHODS):
            break
        active = active_methods([args.old_container, args.container]) | set(running)
        busy = occupied_uuids(command(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits']))
        reserved = {logical for _, _, logical in running.values()}
        for logical, uuid in mapping.items():
            if uuid in busy or logical in reserved or (args.serial and active):
                continue
            candidates = [m for m in METHODS if m not in completed and m not in active]
            if not candidates:
                break
            method = candidates[0]
            stream = (ROOT / f'logs/recovery-{method}.log').open('a')
            code = f'from reproduction.scripts.run_suite import run; run({method!r}, {logical}, False)'
            process = subprocess.Popen(['docker', 'exec', args.container, 'python', '-c', code], stdout=stream, stderr=subprocess.STDOUT)
            running[method] = (process, stream, logical)
            active.add(method)
            print('START', method, 'logical_gpu', logical, 'uuid', uuid, 'client_pid', process.pid, flush=True)
        print('WAIT', json.dumps({'completed': sorted(completed), 'active': sorted(active), 'occupied_gpus': sorted(busy)}), flush=True)
        time.sleep(30)
    (ROOT / 'reproduction/results/full-suite-completed.json').write_text(json.dumps(
        {'methods': METHODS, 'smoke': False, 'recovery_container': args.container}, indent=2) + '\n')
    subprocess.run([sys.executable, '-m', 'reproduction.scripts.report'], check=True)


if __name__ == '__main__':
    main()
