"""Evaluate a frozen list of TextZoom Last checkpoints on the official test set."""
import argparse
import csv
import importlib
import json

import numpy as np
import torch
from reproduction.analysis.blank_audit.core import metrics, score
from reproduction.analysis.blank_audit.infer import batches, write_predictions
from reproduction.analysis.blank_audit.registry import item, sample_records
from reproduction.common import ROOT
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.evaluate import decode_logits

OUT = ROOT/'reproduction/results/textzoom/important-test-20261118'
RUNS = ROOT/'reproduction/runs'
SEEDS = [42,43,44]
NO_WRAPPER = None
SERIES = [
    ('单路低清', 'textzoom-visual-neck-20261117/baseline-seed{seed}', 'visual_neck', 'baseline'),
    ('反向课程', 'textzoom-order/Order-Reverse-seed{seed}', NO_WRAPPER, None),
    ('反向＋Tiny蒸馏', 'textzoom-base-curriculum/KD-Reverse-Tiny-seed{seed}', NO_WRAPPER, None),
    ('反向＋Base蒸馏', 'textzoom-base-curriculum/KD-Reverse-Base-seed{seed}', NO_WRAPPER, None),
    ('单路＋SAFM', 'textzoom-visual-neck-20261117/safm-seed{seed}', 'visual_neck', 'safm'),
    ('末端SAFM＋LSK', 'textzoom-fused-necks-20261117/safm_lsk-seed{seed}', 'fused_necks', 'safm_lsk'),
    ('末端全局选择对照', 'textzoom-fused-necks-20261117/safm_global-seed{seed}', 'fused_necks', 'safm_global'),
    ('早层SAFM', 'textzoom-early-neck-20261117/safm-seed{seed}', 'early_neck', 'safm'),
    ('早层普通卷积', 'textzoom-early-neck-20261117/plain-seed{seed}', 'early_neck', 'plain'),
    ('早层＋频率融合', 'textzoom-early-frequency-20261118/freq-seed{seed}', 'early_frequency', 'freq'),
]
SINGLE = [
    ('固定插入中点','midpoint','chain_parts.model','SlotRecognizer'),
    ('学习插入字符位置','learned','chain_parts.model','SlotRecognizer'),
    ('首块仿射','affine','chain_parts.model','NormRecognizer'),
    ('首块DyT','dyt','chain_parts.model','NormRecognizer'),
    ('首块原卷积重置','mixer-reset','local_mixer.model','MixerRecognizer'),
    ('首块方向卷积','mixer-inception','local_mixer.model','MixerRecognizer'),
]
PAIRS = [
    ('反向课程','单路低清'),('反向＋Tiny蒸馏','反向课程'),('反向＋Base蒸馏','反向课程'),
    ('单路＋SAFM','单路低清'),('末端SAFM＋LSK','反向课程'),('末端SAFM＋LSK','末端全局选择对照'),
    ('早层SAFM','末端SAFM＋LSK'),('早层SAFM','早层普通卷积'),('早层＋频率融合','早层SAFM'),
    ('学习插入字符位置','固定插入中点'),('学习插入字符位置','末端SAFM＋LSK'),
    ('首块DyT','首块仿射'),('首块DyT','单路低清'),('首块方向卷积','首块原卷积重置'),('首块方向卷积','单路低清'),
]


def prepare():
    models = []
    for name, template, module, mode in SERIES:
        for seed in SEEDS:
            models.append(item(name, seed, RUNS/template.format(seed=seed),
                               module=module+'.model' if module else None, cls='NeckRecognizer', mode=mode))
    for name, run, module, cls in SINGLE:
        models.append(item(name, 42, RUNS/'textzoom-chain-parts-20261118'/run,
                           module=module, cls=cls, mode=run.removeprefix('mixer-')))
    test = sorted([row for split in ('easy','medium','hard') for row in sample_records('test/'+split)],
                  key=lambda row: row['sample_id'])
    test_hashes = {h for row in test for h in row['pair_hashes']}
    assert len(test) == len({row['sample_id'] for row in test}) == 4373
    for split in ('train','dev'):
        assert test_hashes.isdisjoint(h for row in sample_records(split) for h in row['pair_hashes'])
    save(OUT/'test-manifest.json', test)
    save(OUT/'protocol.json', dict(models=models, comparisons=PAIRS, test_manifest_sha256=sha(OUT/'test-manifest.json'),
         policy='Fixed Last epoch 30 / 3900 steps. Official TextZoom Test4373, previously exposed. Deterministic LR MSR, FP32 greedy CTC. All planned results reported. No updates or Test-driven selection.'))


def prefix(row):
    return OUT/'predictions'/f"{row['code']}-seed{row['seed']}"


@torch.inference_mode()
def run(shard, shards, *, candidates_only=False):
    protocol = read(OUT/'protocol.json')
    assert protocol['test_manifest_sha256']==sha(OUT/'test-manifest.json')
    groups = batches(read(OUT/'test-manifest.json'), 'test')
    models = protocol['models']
    if candidates_only:
        models = [info for info in models if not info.get('reuse_test_predictions')]
    for info in models[shard::shards]:
        dest = prefix(info)
        path = ROOT/info['checkpoint']
        assert sha(path)==info['checkpoint_sha256']
        model, _, decoder, _ = official_components()
        if info['module']:
            cls = getattr(importlib.import_module('reproduction.textzoom.'+info['module']), info['cls'])
            model = cls(model,info['mode'],info['seed'])
        state = torch.load(path,map_location='cpu',weights_only=False)
        assert state['epoch']==30 and state['global_step']==3900
        model.load_state_dict(state['state_dict'],strict=True)
        del state
        model.cuda().eval()
        rows = []
        for records, x in groups:
            logits = model(x.cuda())
            assert torch.isfinite(logits).all()
            for row,pred in zip(records,decode_logits(logits,decoder.character)):
                rows.append(score(row['sample_id'],row['ground_truth'],pred))
        rows.sort(key=lambda r:r['sample_id'])
        assert len(rows)==len({r['sample_id'] for r in rows})==4373
        report = {'overall':metrics(rows)}
        for difficulty in ('easy','medium','hard'):
            report[difficulty]=metrics([r for r in rows if r['sample_id'].startswith(f'test/{difficulty}/')])
        write_predictions(dest.with_suffix('.jsonl'),rows)
        save(dest.with_suffix('.json'),dict(**info,metrics=report))
        print(info['code'],info['seed'],report['overall']['accuracy'],report['overall']['cer'],flush=True)
        del model


def summarize():
    protocol=read(OUT/'protocol.json')
    entries=[read(prefix(m).with_suffix('.json')) for m in protocol['models']]
    with (OUT/'scores.csv').open('w',newline='') as stream:
        fields=['method','seed','split',*entries[0]['metrics']['overall']]
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in entries:
            for split, m in row['metrics'].items():
                writer.writerow(dict(method=row['code'],seed=row['seed'],split=split,**m))
    md=['# TextZoom Test4373 统一复核','',
        '固定第30轮 Last，在曾使用过的官方测试集上统一推理。词准和 CER 的单位为 %，Dev 列为已归档的同一批检查点结果。Test 列报告跨种子均值 ± 样本标准差。',
        '', '| 方法 | 种子数 | Dev 词准 | Dev CER | Test 词准 | Test CER | Easy 词准 | Medium 词准 | Hard 词准 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    by_name={}
    for row in entries:
        by_name.setdefault(row['code'],{})[row['seed']]=row
    for name, seeds in by_name.items():
        dev = [read((ROOT/row['checkpoint']).parent/'completed.json')['last'] for row in seeds.values()]
        assert all(row['samples']==837 for row in dev)
        values=[f'{100*np.mean([row[key] for row in dev]):.3f}' for key in ('accuracy','cer')]
        for split, metric in [('overall','accuracy'),('overall','cer')]+[(s,'accuracy') for s in ('easy','medium','hard')]:
            stats=[r['metrics'][split][metric] for r in seeds.values()]
            values.append(f'{np.mean(stats):.3f}' + (f' ± {np.std(stats,ddof=1):.3f}' if len(stats)>1 else ''))
        md.append('| '+' | '.join([name,str(len(seeds)),*values])+' |')
    md += ['', '## 同种子配对差值', '', '差值为候选减对照，单位为百分点。95% 区间按图像配对重采样，条件于现有模型种子。',
           '', '| 候选 vs 对照 | 种子 | 词准变化 [95%] | CER 变化 [95%] |', '|---|---|---:|---:|']
    rng=np.random.default_rng(42)
    indexes=rng.integers(0,4373,size=(4000,4373),dtype=np.int32)
    for candidate,reference in protocol['comparisons']:
        a,b=by_name[candidate],by_name[reference]
        seeds=sorted(a.keys()&b.keys())
        word, edits=[],[]
        for seed in seeds:
            x,y=[[json.loads(line) for line in prefix(z[seed]).with_suffix('.jsonl').read_text().splitlines()] for z in (a,b)]
            assert [(r['sample_id'],r['ground_truth']) for r in x]==[(r['sample_id'],r['ground_truth']) for r in y]
            word.append([int(i['correct'])-int(j['correct']) for i,j in zip(x,y)])
            edits.append([i['edits']-j['edits'] for i,j in zip(x,y)])
        chars=np.array([r['characters'] for r in x])
        w=np.mean(word,axis=0); e=np.mean(edits,axis=0)
        w_ci=np.percentile(100*w[indexes].mean(1),[2.5,97.5])
        e_ci=np.percentile(100*e[indexes].sum(1)/chars[indexes].sum(1),[2.5,97.5])
        md.append(f'| {candidate} vs {reference} | {seeds} | {100*w.mean():+.3f} [{w_ci[0]:+.3f}, {w_ci[1]:+.3f}] | {100*e.sum()/chars.sum():+.3f} [{e_ci[0]:+.3f}, {e_ci[1]:+.3f}] |')
    (OUT/'结果.md').write_text('\n'.join(md)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','summarize'])
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    if args.action=='prepare':
        assert not (OUT/'protocol.json').exists()
        prepare()
    elif args.action=='run':
        run(args.shard,args.shards)
    else:
        summarize()
