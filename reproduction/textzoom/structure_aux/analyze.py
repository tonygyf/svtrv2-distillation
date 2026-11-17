"""Frozen Last comparisons; image-paired uncertainty is distinct from seed variance."""
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT/'reproduction/runs/textzoom-structure-20261116'
OUT = ROOT/'reproduction/results/textzoom/structure-aux'
SEEDS = (42, 43, 44)


def read(path):return json.loads(path.read_text())
def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def normalize(s):return re.sub('[^a-zA-Z0-9]','',s).lower()


def predictions(folder):
    rows={}
    for line in (folder/'last-dev-predictions.jsonl').read_text().splitlines():
        row=json.loads(line);gt=normalize(row['ground_truth']);pred=normalize(row['prediction'])
        ops=Levenshtein.editops(gt,pred);counts={tag:sum(x.tag==tag for x in ops) for tag in ('replace','delete','insert')}
        assert sum(counts.values())==row['edits']
        rows[row['sample_id']]=dict(row,gt=gt,pred=pred,S=counts['replace'],D=counts['delete'],I=counts['insert'],length=len(gt),prediction_length=len(pred))
    assert len(rows)==837
    return rows


def metrics(rows):
    values=list(rows.values());chars=sum(x['length'] for x in values)
    return dict(word=100*statistics.mean(x['correct'] for x in values),
        cer=100*sum(x['edits'] for x in values)/chars,
        **{k:sum(x[k] for x in values) for k in ('S','D','I','prediction_length')})


def compare(method):
    pairs=[];blocks=[];cases=[];matching=[]
    for seed in SEEDS:
        af=RUNS/f'{method}-seed{seed}';bf=RUNS/f'baseline-seed{seed}'
        if not (af/'completed.json').exists() or not (bf/'completed.json').exists():return None
        a,b=predictions(af),predictions(bf);assert a.keys()==b.keys()
        ac,bc=read(af/'config.json'),read(bf/'config.json')
        for field in ('initialization_sha256','data_audit_sha256','target_manifest_sha256','official_loss','effective_peak_lr'):
            assert ac[field]==bc[field],field
        am,bm=metrics(a),metrics(b)
        av=[json.loads(x) for x in (af/'events.jsonl').read_text().splitlines()]
        bv=[json.loads(x) for x in (bf/'events.jsonl').read_text().splitlines()]
        ae=[r for r in av if r['event']=='transfer_epoch'];be=[r for r in bv if r['event']=='transfer_epoch']
        assert len(ae)==len(be)==30
        assert all(x['sample_order_sha256']==y['sample_order_sha256'] and x['augmented_input_sha256']==y['augmented_input_sha256'] for x,y in zip(ae,be))
        matching.append(dict(seed=seed,input_and_order_equal_all_30_epochs=True))
        pairs.append(dict(seed=seed,candidate=am,baseline=bm,delta={k:am[k]-bm[k] for k in am}))
        block=[]
        for key in sorted(a):
            x,y=a[key],b[key];assert x['gt']==y['gt']
            block.append([float(x['correct'])-float(y['correct']),x['edits']-y['edits'],x['length']])
            if x['pred']!=y['pred']:
                cases.append(dict(seed=seed,sample_id=key,ground_truth=x['ground_truth'],baseline=y['prediction'],candidate=x['prediction'],
                    edits_change=x['edits']-y['edits'],deletions_change=x['D']-y['D'],length=x['length'],repeated=any(a==b for a,b in zip(x['gt'],x['gt'][1:]))))
        blocks.append(block)
    averaged=np.asarray(blocks).mean(0);rng=np.random.default_rng(20261116);boot=[]
    for _ in range(50):
        idx=rng.integers(0,len(averaged),size=(100,len(averaged)));z=averaged[idx]
        boot.extend(np.stack([100*z[:,:,0].mean(1),100*z[:,:,1].sum(1)/z[:,:,2].sum(1)],1).tolist())
    ci=np.quantile(np.asarray(boot),[.025,.975],axis=0).T.tolist()
    delta={k:statistics.mean(r['delta'][k] for r in pairs) for k in pairs[0]['delta']}
    passed=delta['cer']<=-.3 and all(r['delta']['cer']<0 for r in pairs) and delta['word']>=0 and not all(r['delta']['D']>0 for r in pairs)
    return dict(method=method,paired=pairs,mean_delta=delta,bootstrap_95=dict(word=ci[0],cer=ci[1]),
        uncertainty='5000 resamples of image IDs after seed averaging; excludes training-seed uncertainty; Dev837 exploratory',
        input_checks=matching,advance_gate_passed=passed,
        strong_gain=delta['word']>=1 and delta['cer']<=-.5,
        cases=sorted(cases,key=lambda r:(r['edits_change'],r['sample_id'])))


def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[]
    for folder in sorted(RUNS.glob('*-seed*')):
        if not (folder/'completed.json').exists():continue
        cfg=read(folder/'config.json');done=read(folder/'completed.json')
        assert not done['smoke'] and done['global_step']==3900
        row=dict(method=cfg['method'],seed=cfg['seed'],**metrics(predictions(folder)))
        rows.append(row)
    comparisons=[x for name in ('edge','dctc') if (x:=compare(name)) is not None]
    save(OUT/'comparison.json',dict(rows=rows,comparisons=comparisons,selection='fixed Last; no Test/ESTR'))
    if rows:
        with (OUT/'metrics.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report=['# 结构辅助与DCTC独立对照：后台实验报告','',f'已完成{len(rows)}/9次正式训练；固定Last，Dev837探索性；未评估Test/ESTR。','',
        '|方法|种子数|词准确率均值±标准差|CER均值±标准差|','|---|---|---|---|']
    for method in sorted({r['method'] for r in rows}):
        subset=[r for r in rows if r['method']==method]
        def mean_sd(k):return f"{statistics.mean(r[k] for r in subset):.3f} ± {statistics.stdev(r[k] for r in subset) if len(subset)>1 else 0:.3f}"
        report.append(f"|{method}|{len(subset)}|{mean_sd('word')}|{mean_sd('cer')}|")
    report+=['','## 配对判定']
    for c in comparisons:
        d=c['mean_delta'];report += ['',f"- {c['method']}：词准{d['word']:+.3f}pp，CER{d['cer']:+.3f}pp，删除数{d['D']:+.1f}；推进门槛{'通过' if c['advance_gate_passed'] else '未通过'}。",f"  按图配对95%区间：词准{c['bootstrap_95']['word']}，CER{c['bootstrap_95']['cer']}。只覆盖固定模型的图像抽样，不证明跨来源泛化。"]
    if not comparisons:report+=['','三种子未齐，不下方法结论。']
    report+=['','## 自动执行边界','本批为共同监督基线、HR边缘辅助、独立DCTC各三种子。失败模块不叠加；没有通过识别门槛时停止该分支。后续可靠性/困难区域/课程不能仅因前置训练完成就机械启用。','',
        '结构头只在训练使用；Sobel不是glyph真值。配准筛选只排除结构监督，不排除识别样本。当前方案是论文思想适配，没有预先认定原创性。']
    (OUT/'中文执行报告.md').write_text('\n'.join(report)+'\n')
    print(json.dumps(dict(completed=len(rows),decisions=[{k:c[k] for k in ('method','advance_gate_passed','mean_delta')} for c in comparisons]),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
