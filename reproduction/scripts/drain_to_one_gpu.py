"""Finish in-progress epochs, then continue the full suite on host GPU 1."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from reproduction.scripts.recover_suite import ROOT, active_methods, full_report_complete

CONTAINER = 'svtrv2-cdi-recovery'
OLD_SUPERVISOR = 3008275


def run(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def finish_epoch_and_stop(method):
    folder = ROOT / f'reproduction/runs/full/{method}/stage2'
    checkpoint = folder / 'latest.pth'
    log = folder / 'console.log'
    marker = f'save ckpt to /workspace/reproduction/runs/full/{method}/stage2/latest.pth'
    while True:
        if checkpoint.exists() and marker in log.read_text(errors='replace'):
            # A save log line appears only after torch.save has closed the file.
            code = ("import json,torch; p=torch.load('" +
                    f'/workspace/reproduction/runs/full/{method}/stage2/latest.pth' +
                    "',map_location='cpu',weights_only=False); "
                    "assert p['epoch'] >= 1 and p['optimizer'] is not None and p['scheduler'] is not None; "
                    "print(json.dumps({'epoch':p['epoch'],'global_step':p['global_step']}))")
            info = json.loads(run(['docker', 'exec', CONTAINER, 'python', '-c', code]).splitlines()[-1])
            info['sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            print('CHECKPOINT', method, json.dumps(info), flush=True)
            pattern = f'^python -m reproduction.train --method {method} --stage 2 '
            subprocess.run(['docker', 'exec', CONTAINER, 'pkill', '-TERM', '-f', pattern], check=True)
            print('STOPPED', method, flush=True)
            return
        if method not in active_methods([CONTAINER]):
            raise RuntimeError(f'{method} stopped before its checkpoint was verified')
        time.sleep(15)


def main():
    pending = {'kd', 'rld'}
    while pending:
        for method in list(pending):
            folder = ROOT / f'reproduction/runs/full/{method}/stage2'
            marker = f'save ckpt to /workspace/reproduction/runs/full/{method}/stage2/latest.pth'
            if (folder / 'latest.pth').exists() and marker in (folder / 'console.log').read_text(errors='replace'):
                finish_epoch_and_stop(method)
                pending.remove(method)
            elif method not in active_methods([CONTAINER]):
                raise RuntimeError(f'{method} stopped before its checkpoint was verified')
        if pending:
            print('WAIT FOR EPOCH CHECKPOINT', sorted(pending), flush=True)
            time.sleep(15)
    print('Both extra-GPU methods saved. Waiting for baseline evaluation before replacing supervisor.', flush=True)
    inactive_since = None
    while not full_report_complete('none'):
        if 'none' in active_methods([CONTAINER]):
            inactive_since = None
        elif inactive_since is None:
            inactive_since = time.monotonic()
        elif time.monotonic() - inactive_since > 120:
            print('Baseline no longer active; serial scheduler will resume its latest checkpoint.', flush=True)
            break
        time.sleep(30)
    try:
        os.kill(OLD_SUPERVISOR, signal.SIGTERM)
        os.kill(OLD_SUPERVISOR, signal.SIGCONT)
    except ProcessLookupError:
        pass
    time.sleep(3)
    os.chdir(ROOT)
    print('Starting serial queue on host GPU 1', flush=True)
    os.execv(sys.executable, [sys.executable, '-u', '-m', 'reproduction.scripts.recover_suite', '--host-gpu', '1', '--serial'])


if __name__ == '__main__':
    main()
