"""All fixed Last outcomes, paired errors, image-level intervals and native bars."""
import csv
import json
import re
import statistics
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein
from .run import ROOT,OUT,OLD,NEW,save


def norm(text):return re.sub('[^a-zA-Z0-9]','',text).lower()
def load(path):return [json.loads(x) for x in path.read_text().splitlines()]


def main():
    rows=[];predictions={};events={}
    for root,methods,seeds,prefix in [(ROOT/'reproduction/runs/textzoom-fused-necks-20261117',('safm_lsk',),(42,43,44),'Fuse-'),(ROOT/'reproduction/runs/textzoom-early-neck-20261117',('safm',),(42,43,44),'Early-'),(ROOT/'reproduction/runs/textzoom-cross-scale-20261117',('freq',),(42,43,44),'Cross-'),(NEW,('freq',),(42,43,44),'Combined-')]:
        for method in methods:
            for seed in seeds:
                p=root/f'{method}-seed{seed}'
                if not (p/'completed.json').exists():continue
                completed=json.loads((p/'completed.json').read_text());records=load(p/'last-dev-predictions.jsonl')
                maps={r['sample_id']:r for r in records};assert len(maps)==len(records)==837
                errors={'substitutions':0,'deletions':0,'insertions':0};chars=predchars=words=0
                for r in records:
                    gt,pred=norm(r['ground_truth']),norm(r['prediction']);words+=gt==pred;chars+=len(gt);predchars+=len(pred)
                    assert bool(r['correct'])==(gt==pred) and r['edits']==Levenshtein.distance(gt,pred)
                    for op in Levenshtein.editops(gt,pred):errors[{'replace':'substitutions','delete':'deletions','insert':'insertions'}[op.tag]]+=1
                assert abs(completed['last']['accuracy']-words/837)<1e-12
                assert abs(completed['last']['cer']-sum(errors.values())/chars)<1e-12
                name=prefix+method;predictions[(name,seed)]=maps
                events[(name,seed)]=[r for r in load(p/'events.jsonl') if r['event']=='transfer_epoch']
                rows.append(dict(method=name,seed=seed,word=100*words/837,cer=100*sum(errors.values())/chars,**errors,
                    predicted_characters=predchars,gt_characters=chars,neck_parameters=completed.get('neck_parameters',0)))
    matched=[]
    for key,series in events.items():
        ref=events.get(('Early-safm',key[1]))
        if ref is None:continue
        same=len(series)==len(ref)==30 and all((a['sample_order_sha256'],a['augmented_input_sha256'],a['auxiliary_input_sha256'],a['infeasible_ids'])==(b['sample_order_sha256'],b['augmented_input_sha256'],b['auxiliary_input_sha256'],b['infeasible_ids']) for a,b in zip(series,ref))
        assert same,('Shared input protocol mismatch',key)
        matched.append({'method':key[0],'seed':key[1],'epochs':30,'inputs_and_ctc_ids_match':same})
    comparisons=[];rng=np.random.default_rng(170117)
    for method,control in [('Combined-freq','Early-safm'),('Combined-freq','Cross-freq'),('Combined-freq','Fuse-safm_lsk')]:
        shared=[s for s in (42,43,44) if (method,s) in predictions and (control,s) in predictions]
        if not shared:continue
        keys=sorted(predictions[(control,shared[0])]);word=[];edits=[];seed_deltas=[]
        for seed in shared:
            a,b=predictions[(control,seed)],predictions[(method,seed)];assert a.keys()==b.keys()
            word.append([int(b[k]['correct'])-int(a[k]['correct']) for k in keys]);edits.append([b[k]['edits']-a[k]['edits'] for k in keys])
            ar=next(r for r in rows if (r['method'],r['seed'])==(control,seed));br=next(r for r in rows if (r['method'],r['seed'])==(method,seed))
            seed_deltas.append(dict(seed=seed,word_pp=br['word']-ar['word'],cer_pp=br['cer']-ar['cer']))
        lengths=np.array([len(norm(predictions[(control,shared[0])][k]['ground_truth'])) for k in keys])
        indexes=rng.integers(0,len(keys),(5000,len(keys)));wd=np.array(word).mean(0);ed=np.array(edits).mean(0)
        comparisons.append(dict(method=method,control=control,paired_seeds=seed_deltas,
            word_mean_pp=float(wd.mean()*100),cer_mean_pp=float(ed.sum()/lengths.sum()*100),
            word_image_bootstrap_95ci=np.quantile(wd[indexes].mean(1)*100,[.025,.975]).tolist(),
            cer_image_bootstrap_95ci=np.quantile(ed[indexes].sum(1)/lengths[indexes].sum(1)*100,[.025,.975]).tolist(),
            uncertainty='Paired image bootstrap with seed-average predictions; does not cover training-seed population uncertainty'))
    save(OUT/'comparison.json',dict(rows=rows,paired_comparisons=comparisons,shared_protocol_checks=matched,
        selection='Early SAFM + existing frequency fusion; primary comparison vs Early-safm; seeds42/43/44; fixed Last; Dev837 exploratory; ties and small gains retained; no Test/ESTR'))
    with (OUT/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# 早层SAFM＋频率融合：三种子结果','','主对照为早层SAFM；融合读取增强后的stage0特征。复用已有早层、频率融合及末端模块三种子；本轮仅新增组合的三次训练。固定Last，仅Dev837。','',
        '|方法|seed|词准确率 %|CER %|替换|删除|插入|预测字符数|新增参数|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    lines += [f"|{r['method']}|{r['seed']}|{r['word']:.3f}|{r['cer']:.3f}|{r['substitutions']}|{r['deletions']}|{r['insertions']}|{r['predicted_characters']}|{r['neck_parameters']}|" for r in rows]
    lines+=['','## 跨尺度配对复核','', '|方法|种子数|词准均值±样本SD %|CER均值±样本SD %|','|---|---:|---:|---:|']
    for method in ('Fuse-safm_lsk','Early-safm','Cross-freq','Combined-freq'):
        group=[r for r in rows if r['method']==method]
        if group:lines.append(f"|{method}|{len(group)}|{statistics.mean(r['word'] for r in group):.3f}±{statistics.stdev(r['word'] for r in group) if len(group)>1 else 0:.3f}|{statistics.mean(r['cer'] for r in group):.3f}±{statistics.stdev(r['cer'] for r in group) if len(group)>1 else 0:.3f}|")
    lines+=['','按种子差值及逐图配对区间见comparison.json。区间只覆盖图像抽样，不代表种子总体；所有组保持Reverse、3900更新和同种子输入。组合增加参数及计算，不能将收益直接归因于频率机制。']
    (OUT/'中文结果.md').write_text('\n'.join(lines)+'\n')
    publish(rows)


def publish(rows):
    import swanlab
    from pyecharts.charts import Bar
    from pyecharts import options as opts
    from reproduction.textzoom.structure_aux.swan import DEST,SETTINGS
    run=swanlab.init(project='svtrv2-structure',name='早层SAFM＋频率融合·三种子固定Last汇总',group='早层SAFM与频率融合20261118',mode='local',log_dir=str(DEST),settings=SETTINGS)
    try:
        panels=[('早层SAFM与频率融合组合', rows)]
        for title,data in panels:
            methods=sorted({r['method'] for r in data})
            for key,label in [('word','词准确率↑'),('cer','CER↓')]:
                bar=Bar().add_xaxis(methods).add_yaxis(label,[statistics.mean(r[key] for r in data if r['method']==m) for m in methods])
                bar.set_global_opts(title_opts=opts.TitleOpts(title=title+' · '+label),xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=20)),yaxis_opts=opts.AxisOpts(name='%'))
                run.log({title+'/'+label:swanlab.ECharts(bar,caption='曝光Dev探索，固定Last，逐种子数据及区间见报告')})
        run.finish()
    except Exception:run.finish(state='crashed');raise

if __name__=='__main__':main()
