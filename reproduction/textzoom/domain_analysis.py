"""CPU-only final interpretation of the finite domain-transfer queue."""
import argparse,json,statistics,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/results/textzoom/domain-transfer'

def analyze(data):
    jobs=data['jobs'];references=data['references'];rows=jobs+references;by={(r['code'],r['seed']):r for r in rows if r['status']=='complete'}
    summaries=[]
    for code in dict.fromkeys(r['code'] for r in rows):
        matched=[r for r in rows if r['code']==code and r['status']=='complete' and ('Aligned-E1',r['seed']) in by]
        if not matched:continue
        wa=[100*(r['last']['accuracy']-by['Aligned-E1',r['seed']]['last']['accuracy']) for r in matched]
        ce=[100*(by['Aligned-E1',r['seed']]['last']['cer']-r['last']['cer']) for r in matched]
        summaries.append(dict(code=code,seeds=[r['seed'] for r in matched],word_mean=statistics.mean(100*r['last']['accuracy'] for r in matched),cer_mean=statistics.mean(100*r['last']['cer'] for r in matched),word_gain_pp=statistics.mean(wa),cer_improvement_pp=statistics.mean(ce),word_better_seeds=sum(x>0 for x in wa),cer_better_seeds=sum(x>0 for x in ce),stable_candidate=len(matched)>=3 and all(x>0 for x in ce) and statistics.mean(ce)>=.3 and statistics.mean(wa)>0))
    ablations=[]
    for treatment,control in [('Domain-AK','Domain-A'),('Domain-H','Domain-L'),('Domain-HK','Domain-H'),('Domain-HK','Domain-LK'),('Domain-AHK','Domain-AH'),('Domain-AHK','Domain-ALK')]:
        seeds=sorted(s for c,s in by if c==treatment and (control,s) in by)
        if not seeds:continue
        ablations.append(dict(treatment=treatment,control=control,seeds=seeds,word_gain_pp=statistics.mean(100*(by[treatment,s]['last']['accuracy']-by[control,s]['last']['accuracy']) for s in seeds),cer_improvement_pp=statistics.mean(100*(by[control,s]['last']['cer']-by[treatment,s]['last']['cer']) for s in seeds)))
    return dict(status='complete',summaries=summaries,ablations=ablations,scope='reused development set; matched seeds and fixed Last; no causal or independent-test claim',target_met=any(r['word_gain_pp']>=10 and len(r['seeds'])>=3 for r in summaries))

def main():
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    while True:
        data=json.loads((OUT/'suite.json').read_text())
        if data['status']=='failed':raise RuntimeError(data.get('error'))
        if data['status']=='complete':break
        if not args.wait:raise RuntimeError('Queue not complete; final interpretation withheld')
        time.sleep(30)
    result=analyze(data);tmp=OUT/'decision.tmp';tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');tmp.replace(OUT/'decision.json')
    lines=['# 双分支最终配对汇总','','固定Last，按相同种子对照E1；正差值均表示改善。单种子结果仅供探索。','', '|方法|种子|词准 %|CER %|词准增量 pp|CER改善 pp|','|---|---|---:|---:|---:|---:|']
    for r in result['summaries']:lines.append(f"|{r['code']}|{','.join(map(str,r['seeds']))}|{r['word_mean']:.3f}|{r['cer_mean']:.3f}|{r['word_gain_pp']:+.3f}|{r['cer_improvement_pp']:+.3f}|")
    lines+=['','## 模块增量','']
    for r in result['ablations']:lines.append(f"- {r['treatment']} 对 {r['control']}，种子{r['seeds']}：词准{r['word_gain_pp']:+.3f}pp，CER改善{r['cer_improvement_pp']:+.3f}pp。")
    good=[r['code'] for r in result['summaries'] if r['stable_candidate']]
    lines+=['','三种子候选通过（CER平均改善≥0.3pp、所有种子CER同向、平均词准提高）：'+('、'.join(good) if good else '没有。不得把单种子或组合名称当成稳定提升。'),'相对本轮同条件E1提高10个百分点：'+('满足开发集数值门槛，仍需独立测试。' if result['target_met'] else '未达到。'),'该开发集已被反复使用；即使通过，也需冻结方案后独立来源验证。']
    (OUT/'最终汇总.md').write_text('\n'.join(lines)+'\n');print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
