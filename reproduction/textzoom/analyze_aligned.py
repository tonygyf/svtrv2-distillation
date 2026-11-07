"""Automatic paired development report after the frozen aligned queue completes."""
import argparse,csv,json,time
import numpy as np
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import save,read
from reproduction.textzoom.data import normalize
from reproduction.textzoom.paired_comparison import intervals
OUT=ROOT/'reproduction/results/textzoom/source-alignment';RUN=ROOT/'reproduction/runs/textzoom-aligned'

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        suite=read(OUT/'suite.json')
        if suite['status']=='complete':break
        if suite['status']=='failed':raise RuntimeError(suite.get('error'))
        if not args.watch:raise RuntimeError('Queue has not completed')
        time.sleep(30)
    assert read(OUT/'completion-audit.json')['status']=='passed'
    contrasts=[('Aligned-E3B','Aligned-E1'),('Aligned-Cap','Aligned-E1'),('Aligned-Cap','Aligned-E3B'),('Aligned-Full','Aligned-Cap'),('Aligned-E3B-BaseT','Aligned-E3B'),('Aligned-Cap-BaseT','Aligned-Cap'),('Aligned-Cap-BaseT','Aligned-E3B-BaseT'),('Aligned-Cap-BaseT','Aligned-E1')]
    comparisons=[]
    for candidate,baseline in contrasts:
        edits=[];words=[];lengths=None;identifiers=None
        for seed in [42,43,44]:
            def cases(code):return {r['sample_id']:r for r in [json.loads(x) for x in (RUN/f'{code}-seed{seed}'/'last-dev-predictions.jsonl').read_text().splitlines()]}
            a,b=cases(candidate),cases(baseline);keys=sorted(a);assert len(keys)==837 and set(a)==set(b)
            assert all(a[k]['ground_truth']==b[k]['ground_truth'] for k in keys)
            if identifiers is None:identifiers=keys;lengths=np.array([len(normalize(a[k]['ground_truth'])) for k in keys])
            else:assert identifiers==keys
            edits.append([b[k]['edits']-a[k]['edits'] for k in keys]);words.append([int(a[k]['correct'])-int(b[k]['correct']) for k in keys])
        comparisons.append(dict(candidate=candidate,baseline=baseline,**intervals(edits,words,lengths)))
    result=dict(status='complete',aggregate=suite['aggregate'],comparisons=comparisons,scope='development exploratory paired three seeds; not fresh independent test',target_word_percent=76.069295)
    save(OUT/'paired-analysis.json',result)
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['method','seeds','word_mean_percent','word_std','CER_mean_percent','CER_std'])
        for r in suite['aggregate']:w.writerow([r['code'],','.join(map(str,r['seeds'])),r['accuracy_mean'],r['accuracy_std'],r['cer_mean'],r['cer_std']])
    lines=['# 官方组件对齐后的三种子比较','', '仅开发集固定Last；所有18次训练完成审计通过。','', '|方法|词准 %|CER %|','|---|---:|---:|']
    for r in suite['aggregate']:lines.append(f"|{r['code']}|{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}|{r['cer_mean']:.3f} ± {r['cer_std']:.3f}|")
    lines+=['','## 同种子、同图配对差值（正数为改善）','']
    for r in comparisons:
        ci=r['crossed_seed_image_ci95']['word'];lines.append(f"- {r['candidate']} vs {r['baseline']}: 词准 {r['word_improvement_pp']:+.3f} pp，CER改善 {r['cer_improvement_pp']:+.3f} pp；词准95%探索区间 [{ci[0]:+.3f}, {ci[1]:+.3f}]。")
    lines+=['','排名只适用于当前训练配置和复用开发集。恢复公共组件的收益不是蒸馏贡献；新旧协议不得混合计算算法增量。渐进与固定KD累计系数不同，不能据此单独归因于阶段时机。','SGM、输入和训练配方一起恢复，因此这一轮也不能单独识别哪个旧差异造成历史失败。']
    (OUT/'三种子比较结果.md').write_text('\n'.join(lines)+'\n')
    print('ALIGNED_ANALYSIS_COMPLETE',flush=True)
if __name__=='__main__':main()
