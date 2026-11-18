"""Run the frozen width-mixer comparison when all four trainings finish."""
import time
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from reproduction.textzoom.two_routes.run import JOBS, ROOT, run_command, save

OUT = ROOT/'reproduction/results/textzoom/width-mixer-test'
RUNS = ROOT/'reproduction/runs/textzoom-width-mixer-20261118'
ARMS = [('RCTC 条带卷积','strip',seed) for seed in (42,43,44)]
PREVIOUS = ROOT/'reproduction/results/textzoom/important-test-20261118'


def queue():
    import json
    def read(path):
        return json.loads(path.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    models = []
    pending = [RUNS/f'{mode}-seed{seed}' for _,mode,seed in ARMS]
    save(OUT/'schedule.json',dict(arms=ARMS,checkpoint='Last epoch 30 / 3900 steps',
         comparisons=[['RCTC 条带卷积','单路低清']], partition='previously exposed Test4373'))
    while not all((p/'completed.json').exists() for p in pending):
        if any((p/'failed.json').exists() for p in pending):
            raise RuntimeError('A frozen width-mixer run failed')
        time.sleep(15)
    manifest = (PREVIOUS/'test-manifest.json').read_bytes()
    (OUT/'test-manifest.json').write_bytes(manifest)
    for name,mode,seed in ARMS:
        folder = RUNS/f'{mode}-seed{seed}'
        done = read(folder/'completed.json')
        assert done['epochs']==30 and done['global_step']==3900
        checkpoint = folder/'last.pth'
        with checkpoint.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        models.append(dict(code=name,seed=seed,checkpoint=str(checkpoint.relative_to(ROOT)),
                           checkpoint_sha256=digest,module='width_mixer.model',cls='WidthMixerRecognizer',mode=mode))
    baseline = [m for m in read(PREVIOUS/'protocol.json')['models'] if m['code']=='单路低清']
    assert len(baseline)==3
    (OUT/'predictions').mkdir(exist_ok=True)
    for row in baseline:
        stem=f"单路低清-seed{row['seed']}"
        for suffix in ('.json','.jsonl'):
            dest=OUT/'predictions'/(stem+suffix)
            src=PREVIOUS/'predictions'/(stem+suffix)
            if not dest.exists():
                dest.symlink_to(os.path.relpath(src,dest.parent))
        models.append(dict(row,reuse_test_predictions=True))
    save(OUT/'protocol.json',dict(models=models,comparisons=read(OUT/'schedule.json')['comparisons'],
         test_manifest_sha256=hashlib.sha256(manifest).hexdigest()))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(run_command,job,['reproduction.analysis.width_mixer_test','worker',str(i)],
                          ROOT/'logs'/f'width-mixer-test-gpu{i}.log') for i,job in enumerate(JOBS[:3])]
        for job in jobs:job.result()
    run_command(JOBS[1],['reproduction.analysis.width_mixer_test','summary'],ROOT/'logs'/'width-mixer-test-summary.log')


if __name__ == '__main__':
    import sys
    if len(sys.argv)==1:
        queue()
    else:
        from reproduction.analysis import important_test as test
        test.OUT = OUT
        if sys.argv[1]=='summary':
            test.summarize()
        else:
            test.run(int(sys.argv[2]),3,candidates_only=True)
