"""Paired order/composition evidence; reused development, no new model selection."""
import csv,json
from reproduction.textzoom import staged_repeat_analysis as common
from reproduction.textzoom.order_repeat import ROOT,OUT,RUN,guard,read,save
CODES=['Aligned-E1','Domain-H','StageAux-S1','Order-Reverse','Order-Mixed','Domain-L']
PAIRS=[('Order-Reverse','StageAux-S1'),('Order-Mixed','StageAux-S1'),('Order-Mixed','Domain-H'),('Order-Mixed','Aligned-E1'),('Order-Mixed','Domain-L')]
NAMES={'Aligned-E1':'E1·单LR监督','Domain-H':'H·固定HR辅助','StageAux-S1':'S1·正向课程','Order-Reverse':'反向课程','Order-Mixed':'等曝光随机混合','Domain-L':'双LR·仅seed42'}

def folder_for(code,seed):
    if code.startswith('Order-'):return RUN/f'{code}-seed{seed}'
    return ROOT/f"reproduction/runs/{'textzoom-aligned' if code=='Aligned-E1' else 'textzoom-domain' if code.startswith('Domain-') else 'textzoom-staged-aux'}/{code}-seed{seed}"

def setup():
    # Reuse the existing checked metric and crossed-bootstrap implementation.
    common.CODES=CODES;common.PAIRS=PAIRS;common.NAMES=NAMES;common.OUT=OUT;common.folder_for=folder_for

def interpretation(comparisons):
    by={r['key']:r for r in comparisons}
    def describe(key):
        c=by[key];s=c['statistics'];ci=s['crossed_seed_image_ci95']['cer']
        direction='CER改善' if s['cer_improvement_pp']>0 else 'CER变差' if s['cer_improvement_pp']<0 else 'CER均值相同'
        certainty='探索性区间支持改善方向' if ci[0]>0 else '探索性区间支持变差方向' if ci[1]<0 else '不确定区间跨零，不能确定优劣或等效'
        return f"{NAMES[c['candidate']]} 对 {NAMES[c['control']]}：{direction} {abs(s['cer_improvement_pp']):.3f}pp，{s['cer_improved_seeds']}/{c['n_seeds']}种子CER改善；{certainty}。"
    def errors(key):
        rows=by[key]['per_seed'];parts={k:sum(r['edit_type_reduction'][k] for r in rows) for k in ['replace','delete','insert']}
        return f"{key}三种子计数相加：替换减少{parts['replace']:+d}、删除减少{parts['delete']:+d}、插入减少{parts['insert']:+d}。负数表示增加；同图重复评估，仅描述错误组成，不是独立样本证据。"
    return dict(order=describe('Order-Reverse/StageAux-S1'),fixed_stages=describe('Order-Mixed/StageAux-S1'),quality_composition=describe('Order-Mixed/Domain-H'),baseline=describe('Order-Mixed/Aligned-E1'),reverse_errors=errors('Order-Reverse/StageAux-S1'),mixed_errors=errors('Order-Mixed/Domain-H'),double_lr='双LR只有seed42；其余种子的KD版Domain-LK未用于替代，不能排除三种子下额外LR监督的解释。',next_step='本轮到此停止，不新增KD、自适应选择器或开发集调参。固定本轮完整证据；若准备泛化验证，应先冻结一个简单协议，再预登记独立来源和比较规则。',limits='三个种子、同一837张反复使用的开发图；不确定区间是探索性估计。跨零不是等效证据，辅助LR增强实例的时序也未完全隔离。')

def main():
    guard();setup()
    for course in ['Order-Reverse','Order-Mixed']:
        for seed in [42,43,44]:assert read(OUT/f'audit-{course}-seed{seed}.json')['status']=='passed'
    rows,cases=common.collect();assert len(rows)==32
    summary=common.summarize(rows);comparisons=common.pairwise(cases);decision=interpretation(comparisons)
    assert all(r['n_seeds']==(1 if r['control']=='Domain-L' else 3) for r in comparisons)
    save(OUT/'comparison.json',dict(status='complete',rows=rows,summary=summary,comparisons=comparisons,decision=decision,scope='Fixed Last main, Best auxiliary;32 rows include double-LR seed42 only. Four new runs, reused historical models, no test inference.'))
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    with (OUT/'paired-differences.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['candidate','control','seed','word_gain_pp','cer_improvement_pp','new_correct','lost_correct','edit_reduction','replace_reduction','delete_reduction','insert_reduction'])
        for c in comparisons:
            for r in c['per_seed']:writer.writerow([c['candidate'],c['control'],r['seed'],r['word_gain_pp'],r['cer_improvement_pp'],r['new_correct'],r['lost_correct'],r['edit_reduction'],*[r['edit_type_reduction'][k] for k in ['replace','delete','insert']]])
    lines=['# 质量顺序与多质量辅助 · 三种子复核','','只新增反向课程、等曝光随机混合各seed43/44，合计4次训练；seed42及E1/H/S1全部复用。冻结的原训练入口、30轮3900步、MSR、SGM、MR=3/16、权重0.5/0.5、初始化和数据划分未变。没有KD或新模块。','', '|方法|种子数|Last词准 % ± SD|Last CER % ± SD|','|---|---:|---:|---:|']
    def fmt(m,s):return f'{m:.3f} ± {s:.3f}' if s is not None else f'{m:.3f}（单种子）'
    for r in summary['last']:lines.append(f"|{r['name']}|{r['n']}|{fmt(r['accuracy_mean'],r['accuracy_std'])}|{fmt(r['cer_mean'],r['cer_std'])}|")
    lines+=['','±为种子间样本标准差，不是置信区间。双LR不纳入三种子排名。','', '|候选 / 对照|词准变化 pp|CER改善 pp|CER改善种子|跨种子与图像bootstrap95%区间（CER pp）|','|---|---:|---:|---:|---|']
    for c in comparisons:
        s=c['statistics'];lo,hi=s['crossed_seed_image_ci95']['cer'];lines.append(f"|{NAMES[c['candidate']]} / {NAMES[c['control']]}|{s['word_improvement_pp']:+.3f}|{s['cer_improvement_pp']:+.3f}|{s['cer_improved_seeds']}/{c['n_seeds']}|[{lo:+.3f}, {hi:+.3f}]|")
    for c in comparisons:
        lines+=['',f"## {NAMES[c['candidate']]} 对 {NAMES[c['control']]}",'','|种子|词准变化 pp|CER改善 pp|新增正确|丢失正确|字符编辑减少|','|---|---:|---:|---:|---:|---:|']
        for r in c['per_seed']:lines.append(f"|{r['seed']}|{r['word_gain_pp']:+.3f}|{r['cer_improvement_pp']:+.3f}|{r['new_correct']}|{r['lost_correct']}|{r['edit_reduction']}|")
    lines+=['','## 结论与后续','',*decision.values(),'','## 核验和解释边界','','每个训练ID辅助HR/MR/LR各10次，三域累计各165220次；主LR持续30轮495660次。逐轮主LR图像增强与样本顺序哈希等于同种子S1。随机分配使用私有种子，不扰动训练随机流；随机混合一次辅助前向，不按域拆分。辅助LR沿用当轮PARSeq，不同日程的具体增强实例不相同，因此没有完全隔离纯顺序效应。','','每次训练检查203个优化状态均3900步、编码器/CTC/SGM更新、390个梯度采样有限且非零、官方学习率、源文件和原始权重不变。CTC已知2个不可行训练标签保留zero_infinity及SGM监督，开发集无不可行样本。数据ID及原始图像精确哈希隔离复用既有审计；未声称解决预训练污染和场景近重复。','','Last固定第30轮，Best按开发词准首次最大选取并单独保存；没有运行测试集或按测试集选模。原始权重、曲线和逐样本预测全部保留，SwanLab原生记录及当前复核页面均可查看。','','bootstrap同时重采样种子和相同图像ID；不把三种子视为2511张独立图。未校正场景聚类、多重比较和反复开发选择，不能据此作新颖性、因果或可发表性保证。三种子不能证明方法等效。错误类型依赖编辑路径，只用于描述。']
    (OUT/'中文总结报告.md').write_text('\n'.join(lines)+'\n');guard();print(json.dumps(decision,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
