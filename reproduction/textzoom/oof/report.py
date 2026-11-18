"""Paired, grouped out-of-fold analysis with a fixed decision rule."""
import json
from collections import defaultdict
import numpy as np
from reproduction.common import ROOT
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import read,save
from .split import OUT,SEEDS

ARMS=('original','reverse','tiny')
RUNS=ROOT/'reproduction/runs/textzoom-oof-20261118'


def rows(path):
    return {row['sample_id']:row for row in map(json.loads,path.read_text().splitlines())}


def compare(candidate, reference, ids, groups, folds):
    values={}
    by_fold=defaultdict(list)
    differing=0
    for key in ids:
        a,b=candidate[key],reference[key]
        assert a['ground_truth']==b['ground_truth']
        y=normalize(a['ground_truth'])
        diff=int(a['correct'])-int(b['correct'])
        differing += diff != 0
        stats=np.array([diff,a['edits']-b['edits'],1,len(y)])
        group=(folds[key],groups[key])
        values.setdefault(group,np.zeros(4,dtype=int))
        values[group]+=stats
    for (fold,_),stats in values.items():
        by_fold[fold].append(stats)
    totals=np.zeros(4,dtype=int)
    rng=np.random.default_rng(8231)
    draws=np.zeros((5000,4),dtype=int)
    per_fold=[]
    for fold in sorted(by_fold):
        matrix=np.array(by_fold[fold])
        t=matrix.sum(0)
        per_fold.append([fold,*((100*t[:2]/t[2:]).tolist())])
        totals+=t
        for i in range(0,len(draws),100):
            subset=rng.integers(0,len(matrix),size=(min(100,len(draws)-i),len(matrix)))
            draws[i:i+len(subset)]+=matrix[subset].sum(1)
    samples=100*draws[:,:2]/draws[:,2:]
    return dict(delta=(100*totals[:2]/totals[2:]).tolist(),ci95=np.percentile(samples,[2.5,97.5],axis=0).T.tolist(),
                se=samples.std(0,ddof=1).tolist(),per_fold=per_fold,differing=differing,samples=len(ids))


def historical():
    archive=ROOT/'reproduction/results/textzoom/important-test-20261118'
    records=read(archive/'protocol.json')['models']
    selected={k:{} for k in ('dev','test')}
    for code in ('单路低清','反向课程','反向＋Tiny蒸馏'):
        for seed in SEEDS[:3]:
            r=next(x for x in records if x['code']==code and x['seed']==seed)
            selected['dev'].setdefault(code,[]).append(rows((ROOT/r['checkpoint']).parent/'last-dev-predictions.jsonl'))
            selected['test'].setdefault(code,[]).append(rows(archive/'predictions'/f'{code}-seed{seed}.jsonl'))
    results={}
    for split, arms in selected.items():
        results[split]={}
        for a,b in [('反向＋Tiny蒸馏','反向课程'),('反向课程','单路低清')]:
            aa,bb=arms[a],arms[b]
            keys=sorted(aa[0]);assert all(set(keys)==set(r) for r in aa+bb)
            # Average each image's three seed outcomes before image-level resampling.
            diff=np.array([[int(u[k]['correct'])-int(v[k]['correct']) for k in keys] for u,v in zip(aa,bb)])
            image_delta=diff.mean(0)*100
            rng=np.random.default_rng(42)
            means=np.concatenate([image_delta[rng.integers(0,len(keys),(100,len(keys)))].mean(1) for _ in range(50)])
            results[split][a+' 对 '+b]=dict(accuracy_delta=float(image_delta.mean()),image_paired_se=float(means.std(ddof=1)),
                ci95=np.percentile(means,[2.5,97.5]).tolist(),seed_deltas=(100*diff.mean(1)).tolist(),
                seed_sd=float((100*diff.mean(1)).std(ddof=1)),
                disagreement=float(np.abs(diff).mean()))
    save(OUT/'historical-pairs.json',results)
    print(json.dumps(results,ensure_ascii=False),flush=True)


def main():
    records=read(OUT/'folds.json')['records']
    expected={r['sample_id'] for r in records}
    group={r['sample_id']:r['group'] for r in records}
    fold_of={r['sample_id']:r['fold'] for r in records}
    all_rows={arm:{} for arm in ARMS}
    audit=read(ROOT/'reproduction/results/textzoom/data-audit.json')['splits']
    labels={f"{src}/{r['index']:09d}":normalize(r['word']) for src in ('train1','train2') for r in audit[src]}
    seen=set()
    for fold in range(5):
        holdout={k for k in expected if fold_of[k]==fold}
        vocab={labels[k] for k in expected-holdout}
        seen.update(k for k in holdout if labels[k] in vocab)
        events={}
        for arm in ARMS:
            folder=RUNS/f'fold{fold}-{arm}'
            done=read(folder/'completed.json')
            assert done['seed']==SEEDS[fold] and done['epochs']==30 and not done['smoke']
            part=rows(folder/'heldout.jsonl')
            assert set(part)==holdout and not (set(all_rows[arm]) & holdout)
            all_rows[arm].update(part)
            events[arm]=[x for x in map(json.loads,(folder/'events.jsonl').read_text().splitlines())
                         if x['event']=='transfer_epoch']
        for name in ('sample_order_sha256','augmented_input_sha256'):
            assert len({tuple(x[name] for x in events[a]) for a in ARMS})==1
        assert [x['auxiliary_input_sha256'] for x in events['reverse']]==[x['auxiliary_input_sha256'] for x in events['tiny']]
    keys=sorted(expected)
    comparisons={}
    for a,b in [('tiny','reverse'),('reverse','original')]:
        result=compare(all_rows[a],all_rows[b],keys,group,fold_of)
        result['by_word_exposure']={tag:compare(all_rows[a],all_rows[b],sub,group,fold_of)
            for tag,sub in [('seen',[k for k in keys if k in seen]),('unseen',[k for k in keys if k not in seen])] if sub}
        comparisons[a+'-'+b]=result
    def passes(r):
        return r['ci95'][0][0]>0 and r['delta'][1]<=0
    choice='tiny' if passes(comparisons['tiny-reverse']) else 'reverse' if passes(comparisons['reverse-original']) else 'original'
    arm_metrics={}
    for arm in ARMS:
        aa=list(all_rows[arm].values())
        arm_metrics[arm]=dict(word=100*sum(r['correct'] for r in aa)/len(aa),
            cer=100*sum(r['edits'] for r in aa)/sum(len(normalize(r['ground_truth'])) for r in aa))
    save(OUT/'results.json',dict(samples=len(keys),seen=len(seen),arms=arm_metrics,comparisons=comparisons,choice=choice))
    lines=['# TextZoom 五折交叉拟合','',
           '固定第 30 轮 Last。区间按折内近重复组进行配对 bootstrap，条件于五个已训练模型。','',
           '| 方案 | OOF 词准 % | OOF CER % |','|---|---:|---:|']
    lines += [f"| {arm} | {v['word']:.3f} | {v['cer']:.3f} |" for arm,v in arm_metrics.items()]
    lines += ['', '| 主要比较 | 词准变化及 95% 区间（pp） | CER 变化（pp） |','|---|---:|---:|']
    for label,r in comparisons.items():
        lo,hi=r['ci95'][0]
        lines.append(f"| {label} | {r['delta'][0]:+.3f} [{lo:+.3f}, {hi:+.3f}] | {r['delta'][1]:+.3f} |")
    lines += ['',f'按预先判据，保留方案为 **{choice}**。','',
              '旧开发集已用于多次选型，官方测试集已观测，因此这是冻结流程的交叉拟合验证。场景 ID 不可用，可能仍有未捕获的场景关联。']
    (OUT/'结果.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    import sys
    historical() if len(sys.argv)>1 and sys.argv[1]=='historical' else main()
