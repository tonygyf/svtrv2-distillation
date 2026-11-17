"""All three seeds, fixed Last, old controls unchanged; no score-driven branching."""
import csv
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import save
from reproduction.textzoom import staged_repeat_analysis as common
from reproduction.textzoom.kdltr.run import OUT,RUN,CODE,guard

BASES={'Aligned-E1':'textzoom-aligned','Domain-L':'textzoom-domain','Order-Reverse':'textzoom-order','KD-Reverse-Base':'textzoom-base-curriculum','KD-Reverse-Tiny':'textzoom-base-curriculum'}

def folder(code,seed):
    return (RUN if code==CODE else ROOT/'reproduction/runs'/BASES[code])/f'{code}-seed{seed}'


def main():
    guard()
    common.CODES=list(BASES)+[CODE];common.PAIRS=[(CODE,c) for c in BASES];common.OUT=OUT;common.folder_for=folder
    common.NAMES={c:c for c in common.CODES}
    rows,cases=common.collect();summary=common.summarize(rows);comparisons=common.pairwise(cases)
    save(OUT/'comparison.json',dict(status='complete',dataset='TextZoom/Dev837',classification='CTC adaptation of KD-LTR, not original architecture reproduction',rows=rows,summary=summary,comparisons=comparisons))
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (OUT/'paired-differences.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['candidate','control','seed','word_gain_pp','cer_improvement_pp','new_correct','lost_correct','replace_reduction','delete_reduction','insert_reduction'])
        for c in comparisons:
            for r in c['per_seed']:writer.writerow([c['candidate'],c['control'],r['seed'],r['word_gain_pp'],r['cer_improvement_pp'],r['new_correct'],r['lost_correct'],*[r['edit_type_reduction'][k] for k in ['replace','delete','insert']]])
    lines=['# KD-LTR：Base→Tiny 的 SVTRv2/CTC 适配实验','',
           '三种子42/43/44；30轮3900步；固定Last；Reverse辅助课程与历史监督基线相同。',
           '新增视觉焦点、字符语义对比、beam修正软标签。该CTC改写不等同于论文原模型复现，不把提升预先视为成立。','',
           '| 方法 | 词准% ± SD | CER% ± SD |','|---|---:|---:|']
    for r in summary['last']:lines.append(f"| {r['code']} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['cer_mean']:.3f} ± {r['cer_std']:.3f} |")
    lines+=['','| 对照 | 词准变化pp | CER改善pp | CER改善种子 | 配对交叉区间 |','|---|---:|---:|---:|---|']
    decision=None
    for c in comparisons:
        s=c['statistics'];lines.append(f"| {c['control']} | {s['word_improvement_pp']:+.3f} | {s['cer_improvement_pp']:+.3f} | {s['cer_improved_seeds']}/3 | {s['crossed_seed_image_ci95']['cer']} |")
        if c['control']=='Order-Reverse':
            passed=s['cer_improvement_pp']>=.3 and s['cer_improved_seeds']>=2 and s['word_improvement_pp']>=0
            decision=dict(passes_development_rule=passed,rule='CER均值改善≥.3pp、≥2/3种子改善、词准均值不下降',statistics=s)
    save(OUT/'decision.json',decision)
    lines+=['',f"预设开发门槛：{'通过' if decision['passes_development_rule'] else '未通过'}。这不等于显著性或独立泛化结论。",'',
           '源论文及官方实现存在权重顺序差异，本轮事先采用论文的CE4/visual2/semantic.025/soft20，并按CE4归一化；没有用开发集调权重。',
           'CTC字符后验使用训练标签、HR/LR独立计算；blank不当EOS；软标签保留非blank词表分布；不增加学生推理模块。',
           '对比主LR与辅助数据哈希、初始化、学习率与历史Reverse相同。训练期新增通道投影和共享BiLSTM，额外参数与计算不计入部署模型。',
           '837张开发图已多次参与探索；ESTR60也已暴露，仅统一报告，不用于选算法。未执行TextZoom官方测试集挑选模型。',
           '错误样本、替换/删除/插入变化见error-cases.jsonl.gz与paired-differences.csv。']
    (OUT/'中文三种子报告.md').write_text('\n'.join(lines)+'\n')
    guard();print(decision,flush=True)

if __name__=='__main__':main()
