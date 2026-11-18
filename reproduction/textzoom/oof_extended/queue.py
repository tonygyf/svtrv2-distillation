"""Schedule all 30 extension runs after the original OOF queue releases its cards."""
import concurrent.futures
import hashlib
import json
import queue
import subprocess
import time
from reproduction.textzoom.two_routes.run import JOBS,ROOT,run_command,save
from .plan import OUT,RUNS,ANCHORS,ARMS,COMPARISONS,EPOCHS

BASE=ROOT/'reproduction/results/textzoom/oof-20261118'
PKG='reproduction.textzoom.oof_extended'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def training(job,fold,arm,seeds,smoke=False):
    folder=(ROOT/'reproduction/diagnostics/oof-extended-20261118'/arm
            if smoke else RUNS/f'fold{fold}-{arm}')
    if (folder/'completed.json').exists():
        return
    args=[PKG+'.train','--course','reverse','--teacher','none','--fold',str(fold),
          '--arm',arm,'--seed',str(seeds[fold]),'--output',str(folder.relative_to(ROOT))]
    if smoke:
        args+=['--smoke-steps','3']
    log=ROOT/'logs'/f"oof-ext-{'smoke-' if smoke else f'fold{fold}-'}{arm}.log"
    run_command(job,args,log)


def dispatch(items,seeds,smoke=False):
    pending=queue.Queue()
    for item in items:
        pending.put(item)
    def work(job):
        errors=[]
        while True:
            try:
                item=pending.get_nowait()
            except queue.Empty:
                return errors
            try:
                training(job,*item,seeds,smoke)
            except Exception as error:
                errors.append([item,str(error)])
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(JOBS)) as pool:
        failures=[item for group in pool.map(work,JOBS) for item in group]
    if failures:
        save(OUT/'failures.json',failures)
        raise RuntimeError(failures)


def main():
    baseline=json.loads((BASE/'protocol.json').read_text())
    assert baseline['folds_sha256']==sha(BASE/'folds.json')
    frozen_paths=list((ROOT/'reproduction/textzoom/oof_extended').glob('*.py'))
    for mod in ('visual_neck','visual_next','fused_necks','late_dyt','warm_norm'):
        frozen_paths.append(ROOT/f'reproduction/textzoom/{mod}/model.py')
    protocol=dict(folds_sha256=baseline['folds_sha256'], anchor_protocol_sha256=sha(BASE/'protocol.json'),
                  seeds=baseline['seeds'],epochs=EPOCHS,arms=ARMS,comparisons=COMPARISONS,
                  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(frozen_paths)},
                  interpretation='all exploratory follow-up comparisons; no official Test, no changes to primary OOF analysis')
    target=OUT/'protocol.json'
    if target.exists():
        assert json.loads(target.read_text())==json.loads(json.dumps(protocol))
    else:
        save(target,protocol)
    save(OUT/'queue.json',dict(state='waiting_for_anchor_batch',total=30))
    anchors=[ANCHORS/f'fold{fold}-{arm}'/'completed.json' for fold in range(5)
             for arm in baseline['arms']]
    while True:
        sessions=subprocess.run(['tmux','list-sessions','-F','#{session_name}'],capture_output=True,text=True).stdout.splitlines()
        if 'svtr-oof' not in sessions:
            if not all(p.exists() for p in anchors):
                raise RuntimeError('Anchor training queue ended with missing runs')
            break
        time.sleep(15)
    for job in JOBS:
        index=job['gpu']
        raw=subprocess.check_output(['nvidia-smi',f'--id={index}',
             '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        memory, util=map(int,raw.strip().split(','))
        assert memory<2048 and util<10,f'GPU {index} occupied'
    save(OUT/'queue.json',dict(state='preflight',total=30))
    dispatch([(0,arm) for arm in ARMS],baseline['seeds'],smoke=True)
    save(OUT/'queue.json',dict(state='training',total=30))
    dispatch([(fold,arm) for fold in range(5) for arm in ARMS],baseline['seeds'])
    run_command(JOBS[0],[PKG+'.report'],ROOT/'logs/oof-ext-summary.log')
    save(OUT/'queue.json',dict(state='complete',total=30))


if __name__=='__main__':
    main()
