"""Fixed endpoint interventions; three-seed computation controls, no test selection."""
import csv,json,statistics
from reproduction.textzoom import staged_repeat_analysis as common
from reproduction.textzoom.endpoint_suite import ROOT,OUT,JOBS,folder_for,guard,read,save
CODES=['Aligned-E1','Domain-L','StageAux-S1','Order-Reverse','End-HLM','End-MLH','End-HMH']
NAMES={'Aligned-E1':'E1·单LR监督','Domain-L':'双LR·同前向预算','StageAux-S1':'S1·HR→MR→LR','Order-Reverse':'反向·LR→MR→HR','End-HLM':'HR→LR→MR','End-MLH':'MR→LR→HR','End-HMH':'HR→MR→HR'}
PAIRS=[('Order-Reverse','Aligned-E1'),('Order-Reverse','Domain-L'),('Order-Reverse','StageAux-S1'),('StageAux-S1','Domain-L'),('End-HMH','StageAux-S1'),('End-MLH','Order-Reverse'),('End-HLM','StageAux-S1')]
MECHANISMS={'End-HMH/StageAux-S1':'前20轮相同，仅最后10轮HR与LR的条件对照','End-MLH/Order-Reverse':'最终HR与域总曝光量相同，前两阶段互换','End-HLM/StageAux-S1':'起始HR与域总曝光量相同，中间/末阶段互换'}

def setup():
    common.CODES=CODES;common.NAMES=NAMES;common.PAIRS=PAIRS;common.OUT=OUT;common.folder_for=folder_for

def decisions(comparisons):
    by={c['key']:c for c in comparisons};screens=[]
    for key,role in MECHANISMS.items():
        c=by[key];s=c['statistics'];assert c['seeds']==[42]
        screens.append(dict(key=key,role=role,word_gain_pp=s['word_improvement_pp'],cer_improvement_pp=s['cer_improvement_pp'],flag_for_possible_replication=abs(s['cer_improvement_pp'])>=.3 or abs(s['word_improvement_pp'])>=.6,interpretation='单种子机制筛选；达到幅度门槛也不代表有效或可发表，没有自动补种子。'))
    def describe(key):
        c=by[key];s=c['statistics'];lo,hi=s['crossed_seed_image_ci95']['cer'];wl,wh=s['crossed_seed_image_ci95']['word']
        word=sum(r['word_gain_pp']>0 for r in c['per_seed'])
        return f"{key}：词准变化{s['word_improvement_pp']:+.3f}pp，{word}/3改善，探索性95%区间[{wl:+.3f},{wh:+.3f}]；CER改善{s['cer_improvement_pp']:+.3f}pp，{s['cer_improved_seeds']}/3改善，区间[{lo:+.3f},{hi:+.3f}]。正数为改善。"
    return dict(reference_findings=[describe(a+'/'+b) for a,b in PAIRS[:4]],mechanism_screens=screens,next_step='本轮仅完成预定5次训练，不自动扩展种子、不新增KD/控制器。主指标仍是固定Last CER，不能事后因词准更好而换主指标。机制对照不足以确认最优顺序；先结合补齐的双LR对照判断多质量是否有增量，再冻结少数候选与独立验证规则。',limits='同一837张开发图反复使用；新增顺序只有seed42。跨零不是等效证据，单种子触发门槛只是重复验证建议。HR→MR→HR与S1改变最后域，也改变总曝光；结论只条件于共同前20轮。辅助LR增强实例随epoch不同，未证明预训练无污染。')

def trajectories(comparisons):
    cache={};rows=[];summary=[]
    for c in comparisons:
        selected=[]
        for seed in c['seeds']:
            for code in [c['candidate'],c['control']]:
                if (code,seed) not in cache:
                    vals=[r for r in map(json.loads,(folder_for(code,seed)/'events.jsonl').read_text().splitlines()) if r['event']=='validation']
                    assert [r['epoch'] for r in vals]==list(range(1,31));cache[code,seed]=vals
            for a,b in zip(cache[c['candidate'],seed],cache[c['control'],seed]):
                r=dict(candidate=c['candidate'],control=c['control'],seed=seed,epoch=a['epoch'],word_gain_pp=100*(a['metrics']['accuracy']-b['metrics']['accuracy']),cer_improvement_pp=100*(b['metrics']['cer']-a['metrics']['cer']))
                rows.append(r);selected.append(r)
            end=selected[-1];expected=next(r for r in c['per_seed'] if r['seed']==seed)
            assert abs(end['word_gain_pp']-expected['word_gain_pp'])<1e-10 and abs(end['cer_improvement_pp']-expected['cer_improvement_pp'])<1e-10
        summary.append(dict(key=c['key'],seeds=c['seeds'],cer_at_phase_ends_pp={str(e):statistics.mean(r['cer_improvement_pp'] for r in selected if r['epoch']==e) for e in [10,20,30]},last5_cer_improvement_pp=statistics.mean(r['cer_improvement_pp'] for r in selected if r['epoch']>=26)))
    return rows,summary

def main():
    guard();setup()
    for code,seed,_ in [('Domain-L',42,None)]+JOBS:assert read(OUT/f'audit-{code}-seed{seed}.json')['status']=='passed'
    rows,cases=common.collect();assert len(rows)==30
    summary=common.summarize(rows);comparisons=common.pairwise(cases);decision=decisions(comparisons);curves,curve_summary=trajectories(comparisons)
    save(OUT/'comparison.json',dict(status='complete',rows=rows,summary=summary,comparisons=comparisons,trajectory_summary=curve_summary,decision=decision,scope='Four reference methods three seeds, three endpoint methods seed42 only. FixedLast primary, Best separate. Five new full trainings plus one3-step diagnostic. No test inference.'))
    with (OUT/'epoch-differences.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(curves[0]),lineterminator='\n');w.writeheader();w.writerows(curves)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    with (OUT/'paired-differences.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['candidate','control','seed','word_gain_pp','cer_improvement_pp','new_correct','lost_correct','edit_reduction'])
        for c in comparisons:
            for r in c['per_seed']:w.writerow([c['candidate'],c['control'],r['seed'],r['word_gain_pp'],r['cer_improvement_pp'],r['new_correct'],r['lost_correct'],r['edit_reduction']])
    lines=['# 反向课程机制与同预算监督对照','','本轮5次正式训练：双LR补43/44；HR→LR→MR、MR→LR→HR、HR→MR→HR各seed42。所有30轮3900步，原Tiny推理结构、MSR、SGM、官方监督、优化器与MR构造不变。真实LR主分支全程训练，主辅权重0.5/0.5，无KD。','', '## 三种子固定Last基线','', '|方法|词准确率 % ± SD|CER % ± SD|','|---|---:|---:|']
    for r in summary['last']:
        if r['n']==3:lines.append(f"|{r['name']}|{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}|{r['cer_mean']:.3f} ± {r['cer_std']:.3f}|")
    lines+=['','## seed42固定Last机制对照','', '|方法|词准确率 %|CER %|','|---|---:|---:|']
    for r in rows:
        if r['seed']==42 and r['kind']=='last':lines.append(f"|{r['name']}|{r['accuracy']:.3f}|{r['cer']:.3f}|")
    lines+=['','## 配对结论','',*decision['reference_findings'],'','## 预先限定的机制问题','']
    for r in decision['mechanism_screens']:lines.append(f"- {r['key']}：{r['role']}。词准变化{r['word_gain_pp']:+.3f}pp，CER改善{r['cer_improvement_pp']:+.3f}pp；触发重复验证幅度门槛：{r['flag_for_possible_replication']}。{r['interpretation']}")
    lines+=['','## 阶段末与末五轮的配对CER改善','', '|对照|第10轮 pp|第20轮 pp|第30轮 pp|末五轮平均 pp|','|---|---:|---:|---:|---:|']
    for r in curve_summary:
        if r['key']=='Order-Reverse/Domain-L' or r['key'] in MECHANISMS:
            v=r['cer_at_phase_ends_pp'];lines.append(f"|{r['key']}|{v['10']:+.3f}|{v['20']:+.3f}|{v['30']:+.3f}|{r['last5_cer_improvement_pp']:+.3f}|")
    lines+=['','逐轮差值固定匹配同种子同Epoch，不选择最优轮次。末五轮均值仅描述稳定性，不能替代预定Last主结果或当作额外独立样本。']
    for c in comparisons:
        lines+=['',f"## {NAMES[c['candidate']]} 对 {NAMES[c['control']]}",'','|种子|词准变化 pp|CER改善 pp|新增正确|丢失正确|编辑错误减少|','|---|---:|---:|---:|---:|---:|']
        for r in c['per_seed']:lines.append(f"|{r['seed']}|{r['word_gain_pp']:+.3f}|{r['cer_improvement_pp']:+.3f}|{r['new_correct']}|{r['lost_correct']}|{r['edit_reduction']}|")
    lines+=['','## 审计与边界','','HMH前20轮须与S1的开发指标及训练采样值完全相同；HLM前10轮同S1；MLH前10轮同固定MR；双LR前10轮同相同种子反向课程。每轮主LR顺序与增强哈希同S1。优化器203个状态3900步、梯度采样非零有限、编码器/CTC/SGM更新、官方学习率以及Last/Best预测均检查。','','新训练器只复制冻结入口的课程选项和记录字段，配置以下的优化/保存/评估主体通过AST完全一致检查，且前三步模型、优化器、学习率和随机状态与原S1一致。历史训练源码、权重、日志和上一轮报告保留哈希保护。','','已知2个CTC不可行训练标签保留官方zero_infinity与SGM监督；开发集无不可行样本。复用训练/开发/测试ID及原始图像精确哈希隔离审计；场景近重复与预训练数据污染未解决。Best仅开发词准首次最高选择，主比较固定Last；没有新增测试推理。','','同一837图像在多个种子上重复评估，不是独立的2511图。探索性区间未校正场景聚类、多重比较和反复开发筛选。新增顺序单种子结果不能替代多种子结论。错误类型依赖编辑路径，不证明CTC内部机制。','',decision['next_step'],decision['limits']]
    (OUT/'中文总结报告.md').write_text('\n'.join(lines)+'\n');guard();print(json.dumps(decision,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
