"""Three pre-fixed Last models on exposed ESTR60; descriptive, no selection."""
import csv
import json
import statistics
import time
import torch
from PIL import Image
from reproduction.estr import evaluate as shared
from reproduction.estr.curriculum import paired,predictions
from reproduction.textzoom.aligned.components import OfficialPairs
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.moment_kd.run import ROOT,RUN,SEEDS,CODE,guard

OUT=ROOT/'reproduction/results/estr/moment-kd-20261113'


def main():
    guard();OUT.mkdir(parents=True,exist_ok=True)
    original=shared.OUT;source=read(original/'protocol.json');items=[]
    for seed in SEEDS:
        path=RUN/f'{CODE}-seed{seed}'
        assert read(path/'completed.json')['global_step']==3900
        checkpoint=path/'last.pth'
        items.append(dict(code=CODE,seed=seed,size='tiny',kind='last',checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=sha(checkpoint)))
    protocol=dict(registered_at=time.time(),checkpoints=items,images=source['images'],
        scoring=source['scoring'],inference=source['inference'],source=source['source'],revision=source['revision'],
        selection='Exactly three epoch30 Last models; one frozen loss, no ESTR tuning or checkpoint selection',
        score_exposed=True,fresh_blind_test_eligible=False,algorithm_selection_allowed=False,
        shared_evaluator_sha256=sha(ROOT/'reproduction/estr/evaluate.py'))
    if not (OUT/'protocol.json').exists():save(OUT/'protocol.json',protocol)
    stored=read(OUT/'protocol.json')
    for key in ['checkpoints','images','shared_evaluator_sha256']:assert stored[key]==protocol[key]
    records={r['sample_id']:r for r in source['images']};groups={}
    resizer=OfficialPairs('dev',augment=False).resizer;torch.set_num_threads(2)
    for r in source['images']:
        assert sha(ROOT/r['image_path'])==r['sha256']
        with Image.open(ROOT/r['image_path']) as image:
            image=image.convert('RGB');ratio=max(1,min(12,round(image.width/image.height)))
            value=resizer.resize_norm_img({'image':image},ratio,padding=False)['image']
        groups.setdefault(tuple(value.shape),[]).append((r['sample_id'],value))
    shared.OUT=OUT
    evaluated=[shared.evaluate_one(item,groups,records) for item in items]
    rows=[];pairs=[];summaries=[]
    parents={CODE:OUT,'KD-Reverse-Base':ROOT/'reproduction/results/estr/base-curriculum-20261113','Order-Reverse':original}
    for code,parent in parents.items():
        for seed in SEEDS:
            p=parent/f'{code}-seed{seed}-predictions.jsonl';values=predictions(p)
            assert len(values)==60 and sum(v['characters'] for v in values)==380
            rows.append(dict(code=code,seed=seed,accuracy=100*sum(v['correct'] for v in values)/60,cer=100*sum(v['edits'] for v in values)/380))
            if code!=CODE:
                new=predictions(OUT/f'{CODE}-seed{seed}-predictions.jsonl')
                pairs.append(dict(candidate=CODE,control=code,seed=seed,**paired(new,values)))
        subset=[r for r in rows if r['code']==code]
        summaries.append(dict(code=code,**{key+suffix:fn(r[key] for r in subset) for key in ['accuracy','cer'] for suffix,fn in [('_mean',statistics.mean),('_std',statistics.stdev)]}))
    save(OUT/'comparison.json',dict(status='complete',dataset='ESTR/test_real exposed60',rows=rows,summary=summaries,pairs=pairs,
        new_evaluations=3,reused_evaluations=6,unique_images=60,algorithm_selection_allowed=False,fresh_blind_test_eligible=False))
    for name,values in [('metrics.csv',rows),('paired-differences.csv',pairs)]:
        with (OUT/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n");writer.writeheader();writer.writerows(values)
    lines=['# 新长度矩蒸馏：ESTR60固定Last补测','',
        '只补测新候选三个固定第30轮Last；无KD与原Base KD复用已有预测。ESTR分数早已暴露，仅60张380字符，来源与预训练重叠未排除，不能称为独立盲测或据此再调损失。','',
        '| 方法 | 词准% ± SD | CER% ± SD |','|---|---:|---:|']
    for r in summaries:lines.append(f"| {r['code']} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['cer_mean']:.3f} ± {r['cer_std']:.3f} |")
    lines+=['','每个种子每张图相当于1.667pp。三个种子不等于180张独立图片；与Dev分别解释，不用ESTR冲淡Dev负结果。']
    (OUT/'中文ESTR报告.md').write_text('\n'.join(lines)+'\n')
    for item in items:assert sha(ROOT/item['checkpoint'])==item['checkpoint_sha256']
    guard();save(OUT/'completed.json',dict(status='complete',evaluations=3,unique_images=60,no_training=True,no_selection=True,completed_at=time.time()))


if __name__=='__main__':main()
