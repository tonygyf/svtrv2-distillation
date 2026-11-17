"""Predeclared dynamic-vs-random analysis, plus static and no-extra-augmentation context."""
import json
import statistics
import csv
from pathlib import Path
import numpy as np
from reproduction.textzoom.structure_aux.analyze import metrics,predictions,save
ROOT=Path(__file__).resolve().parents[3]
RUNS=ROOT/'reproduction/runs/textzoom-stage5'
OUT=ROOT/'reproduction/results/textzoom/stage5'
SEEDS=(42,43,44)


def folder(policy,seed):return RUNS/f'{policy}-seed{seed}'
def read(p):return json.loads(p.read_text())
def epochs(f):return [r for l in (f/'events.jsonl').read_text().splitlines() if (r:=json.loads(l))['event']=='transfer_epoch']


def paired(candidate):
    rows=[];blocks=[];checks=[]
    for seed in SEEDS:
        a,b=folder(candidate,seed),folder('random',seed)
        if not (a/'completed.json').exists() or not (b/'completed.json').exists():return None
        ac,bc=read(a/'completed.json'),read(b/'completed.json');assert ac['warmup_digest']==bc['warmup_digest']
        ae,be=epochs(a),epochs(b);assert len(ae)==len(be)==30
        assert all(x['sample_order_sha256']==y['sample_order_sha256'] and x['severity_counts']==y['severity_counts'] for x,y in zip(ae,be))
        assert all(x['augmented_input_sha256']==y['augmented_input_sha256'] for x,y in zip(ae[:5],be[:5]))
        checks.append(dict(seed=seed,warmup_exact=True,quota_and_order_matched_all_epochs=True))
        ap,bp=predictions(a),predictions(b);assert ap.keys()==bp.keys()
        am,bm=metrics(ap),metrics(bp);rows.append(dict(seed=seed,candidate=am,random=bm,delta={k:am[k]-bm[k] for k in am}))
        blocks.append([[float(ap[k]['correct'])-float(bp[k]['correct']),ap[k]['edits']-bp[k]['edits'],ap[k]['length']] for k in sorted(ap)])
    z=np.asarray(blocks).mean(0);rng=np.random.default_rng(20261116);samples=[]
    for _ in range(50):
        idx=rng.integers(0,len(z),size=(100,len(z)));v=z[idx]
        samples.extend(np.stack([100*v[:,:,0].mean(1),100*v[:,:,1].sum(1)/v[:,:,2].sum(1)],1).tolist())
    interval=np.quantile(samples,[.025,.975],axis=0).T.tolist();delta={k:statistics.mean(r['delta'][k] for r in rows) for k in rows[0]['delta']}
    return dict(candidate=candidate,reference='random',paired=rows,mean_delta=delta,checks=checks,bootstrap_95=dict(word=interval[0],cer=interval[1]),
        uncertainty='image-ID bootstrap after averaging fixed seed predictions; excludes seed uncertainty; exposed Dev837',
        advance_gate_passed=delta['cer']<=-.3 and sum(r['delta']['cer']<0 for r in rows)==3 and delta['word']>=0 and not all(r['delta']['D']>0 for r in rows))


def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[]
    for policy in ('random','static','dynamic'):
        for seed in SEEDS:
            f=folder(policy,seed)
            if not (f/'completed.json').exists():continue
            c=read(f/'completed.json');assert not c['smoke'] and c['global_step']==3900
            rows.append(dict(method=c['method'],seed=seed,**metrics(predictions(f))))
    comparisons=[x for p in ('static','dynamic') if (x:=paired(p)) is not None]
    report=['# Stage5：等配额增强课程','',f'完成{len(rows)}/9次正式训练。主比较预设为Dynamic vs Random；Static是机制对照。固定Last，仅Dev837。','',
        '|方法|种子数|词准均值±标准差|CER均值±标准差|','|---|---|---|---|']
    context=[]
    for seed in SEEDS:
        f=ROOT/f'reproduction/runs/textzoom-structure-20261116/baseline-seed{seed}'
        if (f/'completed.json').exists():context.append(dict(method='B0：原增强',seed=seed,**metrics(predictions(f))))
    for name in sorted({r['method'] for r in rows+context}):
        subset=[r for r in rows+context if r['method']==name]
        def fmt(key):return f"{statistics.mean(r[key] for r in subset):.3f} ± {statistics.stdev(r[key] for r in subset) if len(subset)>1 else 0:.3f}"
        report.append(f"|{name}|{len(subset)}|{fmt('word')}|{fmt('cer')}|")
    for c in comparisons:
        d=c['mean_delta'];report+=['',f"{c['candidate']} 对 Random：词准{d['word']:+.3f}pp，CER{d['cer']:+.3f}pp，删除{d['D']:+.1f}；门槛{'通过' if c['advance_gate_passed'] else '未通过'}。",f"配对区间：{c['bootstrap_95']}。只覆盖图像抽样，不能证明训练随机性或来源泛化。"]
    report+=['','## 解释边界','B0没有本轮额外退化，只作上下文；课程收益必须首先看Dynamic vs Random。三种策略配额一致，但按样本的累计曝光身份不同，不能解释成纯顺序效应。CTC难度来自增强视图，含增强导致的难度，不是无偏的图像内在质量。没有新教师、新loss、新结构、测试集挑选或原创性声明。']
    save(OUT/'comparison.json',dict(rows=rows,context=context,comparisons=comparisons))
    (OUT/'中文执行报告.md').write_text('\n'.join(report)+'\n')
    if rows:
        with (OUT/'metrics.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(completed=len(rows),decisions=[{k:c[k] for k in ('candidate','advance_gate_passed','mean_delta')} for c in comparisons]),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
