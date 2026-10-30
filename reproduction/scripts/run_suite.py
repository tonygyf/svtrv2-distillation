"""Fail-fast, restartable queue for all five two-stage student experiments."""
import argparse
import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHODS = ['none', 'kd', 'rld', 'skd', 'rld_skd']


def run(method, gpu, smoke=False):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    prefix = ROOT / 'reproduction/runs' / ('smoke' if smoke else 'full') / method
    for stage in [1, 2]:
        output = prefix / f'stage{stage}'
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'completed.json').exists():
            continue
        cmd = ['python', '-m', 'reproduction.train', '--method', method, '--stage', str(stage),
               '--epochs', '1' if smoke else '20', '--batch-size', '16' if smoke else '1024',
               '--output', str(output)]
        if smoke:
            cmd += ['--smoke-steps', '5', '--data-ratio', '0.01']
        if stage == 2:
            cmd += ['--pretrained', str(prefix / 'stage1/latest.pth')]
        checkpoint = output / 'latest.pth'
        if checkpoint.exists() and not smoke:
            cmd += ['--resume', str(checkpoint)]
        with (output / 'console.log').open('a') as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    # Reload through the strict CTC-only inference model and evaluate held-out data.
    output = ROOT / f'reproduction/results/{"smoke" if smoke else "full"}-{method}.json'
    cmd = ['python', '-m', 'reproduction.evaluate', '--checkpoint', str(prefix / 'stage2/latest.pth'),
           '--suite', 'common' if smoke else 'all', '--output', str(output)]
    if smoke:
        cmd += ['--limit-batches', '1']
    else:
        cmd += ['--conditions', 'clean', 'dark', 'noise', 'blur']
    with (prefix / 'evaluation.log').open('a') as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--gpus', nargs='+', type=int, default=[0, 1, 2])
    args = parser.parse_args()
    # Each worker owns one GPU and processes its assigned methods sequentially.
    def worker(index, gpu):
        for method in METHODS[index::len(args.gpus)]:
            print(f'START {method} gpu={gpu} smoke={args.smoke}', flush=True)
            run(method, gpu, args.smoke)
            print(f'COMPLETE {method}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(worker, i, gpu) for i, gpu in enumerate(args.gpus)]
        for future in futures:
            future.result()
    (ROOT / f'reproduction/results/{"smoke" if args.smoke else "full"}-suite-completed.json').write_text(
        json.dumps({'methods': METHODS, 'smoke': args.smoke}, indent=2) + '\n')


if __name__ == '__main__':
    main()
