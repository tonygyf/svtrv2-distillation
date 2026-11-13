"""Paired effects of adding KD and of changing Tiny -> Base teacher capacity."""
import csv
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save
from reproduction.textzoom import staged_repeat_analysis as common
from reproduction.textzoom.base_curriculum.run import OUT,RUN,SETTINGS,SEEDS,code_for,reference,guard,audit

BASES={'Aligned-E1':('textzoom-aligned','E1 单LR'),
       'Domain-L':('textzoom-domain','双LR监督'),
       'Order-Reverse':('textzoom-order','反向课程'),
       'End-HMH':('textzoom-endpoint','HMH'),
       'StageAux-S1':('textzoom-staged-aux','S1 正向课程')}
NEW=[code_for(c,t) for c,t in SETTINGS]
PAIRS=[('KD-Reverse-Base','Order-Reverse'),('KD-Reverse-Tiny','Order-Reverse'),
       ('KD-Reverse-Base','KD-Reverse-Tiny'),('KD-HMH-Base','End-HMH'),
       ('KD-S1-Base','StageAux-S1'),('KD-HMH-Base','Order-Reverse'),
       ('KD-S1-Base','Order-Reverse'),('KD-Reverse-Base','Domain-L'),
       ('KD-Reverse-Base','Aligned-E1')]


def folder(code,seed):
    if code in NEW:return RUN/f'{code}-seed{seed}'
    return ROOT/f'reproduction/runs/{BASES[code][0]}/{code}-seed{seed}'


def main():
    guard()
    for c,t in SETTINGS:
        for s in SEEDS:audit(c,t,s)
    common.CODES=list(BASES)+NEW;common.PAIRS=PAIRS;common.OUT=OUT;common.folder_for=folder
    common.NAMES={code:item[1] for code,item in BASES.items()}|{code:code for code in NEW}
    rows,cases=common.collect();assert len(rows)==54
    summary=common.summarize(rows);comparisons=common.pairwise(cases)
    decisions=[]
    for c in comparisons:
        s=c['statistics'];passes=s['cer_improvement_pp']>=.3 and s['cer_improved_seeds']>=2 and s['word_improvement_pp']>=0
        decisions.append(dict(comparison=c['key'],passes_preregistered_rule=passes,
            cer_mean_improvement_pp=s['cer_improvement_pp'],word_mean_improvement_pp=s['word_improvement_pp'],
            cer_improved_seeds=s['cer_improved_seeds'],crossed_interval_excludes_zero=s['crossed_seed_image_ci95']['cer'][0]>0))
    save(OUT/'comparison.json',dict(status='complete',dataset='TextZoom/train-dev837',checkpoint='Last30',rows=rows,summary=summary,
         comparisons=comparisons,decisions=decisions,scope='Three paired seeds on repeatedly reused Dev837; no test-based selection; unadjusted exploratory intervals.'))
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (OUT/'paired-differences.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['candidate','control','seed','word_gain_pp','cer_improvement_pp','new_correct','lost_correct','edit_reduction','replace_reduction','delete_reduction','insert_reduction'])
        for c in comparisons:
            for r in c['per_seed']:w.writerow([c['candidate'],c['control'],r['seed'],r['word_gain_pp'],r['cer_improvement_pp'],r['new_correct'],r['lost_correct'],r['edit_reduction'],*[r['edit_type_reduction'][k] for k in ['replace','delete','insert']]])
    for row in rows:
        if row['code'] not in NEW:continue
        save(OUT/f"{row['code']}-seed{row['seed']}-{row['kind']}.json",dict(experiment=row['code'],seed=row['seed'],checkpoint_kind=row['kind'],
            protocol='official-components-nativeMSR-SGM-30epoch-v1',predictions_file=row['source']+f"/{row['kind']}-dev-predictions.jsonl",
            rows=[dict(dataset='TextZoom/train-dev837',condition='LR',samples=837,dataset_samples=837,partial=False,
                       accuracy=row['accuracy']/100,cer=row['cer']/100,correct=row['correct'],character_errors=row['character_errors'],characters=row['characters'])]))
    lines=['# Base→Tiny 跨质量课程蒸馏：三种子对照（2026-11-13）','',
           '新增12次正式训练；相同官方Tiny初始化、MSR、SGM、优化器、LR数据顺序、增强、MR构造和3900步预算。',
           '冻结官方Base教师接收HR；反向课程另以冻结Tiny教师执行相同KD。部署始终只有原Tiny与LR输入。','',
           '## 固定第30轮 Last 主结果','','| 方法 | 词准% ± SD | CER% ± SD |','|---|---:|---:|']
    for r in summary['last']:lines.append(f"| {common.NAMES[r['code']]} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['cer_mean']:.3f} ± {r['cer_std']:.3f} |")
    lines+=['','## 同种子增量（正值表示候选改善）','','| 候选 / 对照 | 词准 pp | CER改善 pp | CER改善种子 | CER交叉bootstrap95%区间 | 开发门槛 |','|---|---:|---:|---:|---|---|']
    for c,d in zip(comparisons,decisions):
        s=c['statistics'];ci=s['crossed_seed_image_ci95']['cer']
        lines.append(f"| {c['key']} | {s['word_improvement_pp']:+.3f} | {s['cer_improvement_pp']:+.3f} | {s['cer_improved_seeds']}/3 | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {'通过' if d['passes_preregistered_rule'] else '未通过'} |")
    lines+=['','门槛：CER平均改善≥0.3pp、至少2/3种子改善、平均词准确率不下降。通过仅表示值得继续；不等于统计显著或独立泛化成功。',
            '', '## 归因与限制','',
            '- KD-Reverse-Base vs Order-Reverse 是本轮主问题；Base vs Tiny KD 检验教师容量的额外作用。',
            '- HMH/S1叠加Base KD先与各自无KD版本比较，再与反向课程比较；跨课程优劣不能直接归因为蒸馏。',
            '- 复核逐轮主LR、辅助输入与采样哈希、学习率、初始化；教师状态哈希不变、参数无梯度；学生更新且推理参数数目5128255。',
            '- 两次监督前向与原课程保持相同；新增教师推理和KD增加训练计算，预算匹配指相同优化器步数/样本曝光，并非相同FLOPs。',
            '- 保存Best及对应预测作辅助，主结论不根据Best或测试集挑选。',
            '- 837张开发图已经用于大量方案探索；三种子稳定性不能代替独立泛化。区间未校正场景相关和多重比较。',
            '- ESTR另有固定检查点评估，仅60张且预训练来源资格未完整确认；本轮未用其分数选方案。',
            '- 当前结果仅检验这套固定置信度K4序列KD，不能外推所有Base教师/蒸馏机制都有效或无效。',
            '', '逐样本错误变化、替换/插入/删除、每种子的新增和丢失正确词均见配对CSV和error-cases.jsonl.gz。']
    (OUT/'中文三种子总结.md').write_text('\n'.join(lines)+'\n')
    save(OUT/'verification.json',dict(status='passed',new_training_runs=12,matched_seed_comparisons=len(comparisons),
        preserved_historical_artifacts=True,teacher_frozen_all_runs=True,student_updated_all_runs=True,inference_parameters=5128255,
        strict_input_order_auxiliary_lr_audits=12,selection='fixedLast',no_test_selection=True))
    guard();print('FINAL',decisions,flush=True)


if __name__=='__main__':main()
