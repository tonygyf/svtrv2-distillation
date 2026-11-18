"""Publish a compact, read-only status for the two scheduled SVTRv2 batches."""
import argparse
import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPRO = HERE.parents[1]
OUT = HERE/'static'/'assembly-progress.json'
SEEDS = (42, 43, 44)
STEPS = 3900


def snapshot(batch, mode, sessions, dependency=None, train_session=None, serial=False, arms=None):
    root = REPRO/'results'/'textzoom'/f'{batch}-test'
    if arms is None:
        arms = [f'{mode}-seed{seed}' for seed in SEEDS]
    runs = [REPRO/'runs'/f'textzoom-{batch}-20261118'/name for name in arms]
    report = (root/'结果.md').is_file()
    predictions = (root/'predictions')
    tested = sum(p.is_file() and not p.is_symlink() for p in predictions.glob('*.json'))
    active, queued, done, failed = [], 0, 0, False
    total_steps = 0
    for folder in runs:
        failed |= (folder/'failed.json').is_file()
        if (folder/'completed.json').is_file():
            total_steps += STEPS
            done += 1
        elif (folder/'progress.json').is_file():
            row = json.loads((folder/'progress.json').read_text())
            total_steps += min(row['step'], STEPS)
            active.append(row)
        else:
            queued += 1
    remaining = max(0, 100 - 90*total_steps/(STEPS*len(runs))
                    - 9*min(tested,len(runs))/len(runs) - int(report))
    if report:
        return dict(phase='complete',remaining=0,seconds=0)
    train_alive = (train_session or f'svtr-{batch}') in sessions
    test_alive = f'svtr-{batch}-test' in sessions
    if failed or (done<len(runs) and not train_alive) or not test_alive:
        return dict(phase='blocked',remaining=remaining,seconds=None)
    if queued and dependency and dependency['phase']=='blocked':
        return dict(phase='blocked',remaining=remaining,seconds=None)
    default = 470 if batch=='dual-head' else 610
    full = max([default]+[a.get('elapsed_seconds',0)+a['remaining_seconds'] for a in active])
    running = max([0]+[a['remaining_seconds'] for a in active])
    waiting = (dependency.get('seconds') or 0) if dependency and queued else 0
    if serial and queued and active:
        waiting = active[0]['remaining_seconds']
    train_seconds = max(running,waiting+full if queued else 0)
    test_seconds = (90 if batch=='dual-wide' else 65) if tested<len(runs) else 0
    return dict(phase='running',remaining=remaining,seconds=round(train_seconds+test_seconds+10))


def research_progress():
    """Score the bounded research route using complete, matched Last runs only."""
    root = REPRO/'runs'

    def series(directory, prefix):
        paths = [root/directory/f'{prefix}{seed}'/'completed.json' for seed in SEEDS]
        if not all(path.is_file() for path in paths):
            return None
        records = [json.loads(path.read_text()) for path in paths]
        if any(row['global_step'] != STEPS or row['last']['samples'] != 837 for row in records):
            return None
        return {key:100*sum(row['last'][key] for row in records)/len(records) for key in ('accuracy','cer')}

    baseline = series('textzoom-domain','Domain-H-seed')
    candidates = [
        ('字符计数','textzoom-dual-count-20261118','count-seed'),
        ('横向采样','textzoom-dual-wide-20261118','wide-seed'),
        ('识别头局部混合','textzoom-dual-head-20261118','local-seed'),
        ('门控识别头','textzoom-dual-gated-head-20261118','gated-seed'),
    ]
    verified = [(label,series(folder,prefix)) for label,folder,prefix in candidates]
    verified = [(label,metric) for label,metric in verified if metric]
    target = 70.0
    leader = max(verified,key=lambda item:item[1]['accuracy'],default=(None,None))
    dev_passed = any(m['accuracy']>=target and m['cer']<=baseline['cer']
                     for _,m in verified) if baseline else False
    evidence = [
        dict(label='三种子双路基线',met=baseline is not None),
        dict(label='Dev 词准达标且 CER 不升',met=dev_passed),
        dict(label='冻结方案后独立验证',met=False),
        dict(label='机制对照与论文成稿',met=False),
    ]
    return dict(target=target,baseline=baseline,leader=leader[0],best=leader[1],
                evidence=evidence,round_days='1–2 个工作日',paper_days='3–5 个工作日')


def publish():
    process = subprocess.run(['tmux','list-sessions','-F','#{session_name}'],text=True,capture_output=True)
    sessions = set(process.stdout.splitlines())
    gated = snapshot('dual-gated-head','gated',sessions,train_session='svtr-parts-next',serial=True)
    norm = snapshot('warm-norm','dyt',sessions,train_session='svtr-parts-next',serial=True)
    if 'svtr-warm-mixing' in sessions or (REPRO/'results/textzoom/warm-mixing-test/结果.md').is_file():
        norm = snapshot('warm-mixing',None,sessions,arms=['convglu-seed42','inception-seed42'])
    if 'svtr-later-parts' in sessions or 'svtr-width-mixer-test' in sessions or (REPRO/'results/textzoom/width-mixer-test/结果.md').is_file():
        norm = snapshot('width-mixer','strip',sessions,train_session='svtr-later-parts',serial=True)
    wide, head = gated, norm
    temporary = OUT.with_suffix('.tmp')
    temporary.write_text(json.dumps({'updated_at':time.time(),'routes':[wide,head],'research':research_progress(),'parts':{'explored':4+int((REPRO/'results/textzoom/width-mixer-test/结果.md').is_file()),'total':8,'current':'FFN／方向卷积 · 单点替换'}})+'\n')
    temporary.replace(OUT)
    return all(r['phase']=='complete' for r in (wide,head))


if __name__ == '__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--watch',action='store_true')
    flags=args.parse_args()
    while True:
        if publish() or not flags.watch:
            break
        time.sleep(12)
